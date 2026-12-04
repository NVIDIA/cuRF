// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Owned copies of the Simulator's typed configuration, their checks, the dwell timing
 * and identity rules, the knot coverage check and the pipeline build (typed values ->
 * scenario tree -> pipeline tree), and, in the test build only, the tests' access to a
 * Simulator.
 *
 * Apart from the test access (defined with the Simulator), nothing here touches CUDA or a
 * Session: the functions are pure host code, so the tests can call them directly to compare
 * the generated pipeline with the scenario expansion.
 */
#pragma once

#include <array>
#include <cstdint>
#include <curf/simulation/radio/fmcw_timeline.hpp>
#include <curf/simulator/config/tree.hpp>
#include <curf/simulator/simulator.hpp>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace curf {
  class Registry;
}  // namespace curf

namespace curf::scenario_detail {
  class Node;
  struct Pipeline;
}  // namespace curf::scenario_detail

namespace curf::simulator_detail {
  using namespace curf::sim;
  using sim::Mode;
  // curf::WaveformFamily (the radio models') shares the name.
  using sim::SampleDomain;
  using sim::WaveformFamily;
  using Vec3 = std::array<double, 3>;
  using Quat = std::array<double, 4>;
  using Complex = std::array<double, 2>;

  /// @{
  /**
   * The bounds on what the pipeline's point carriers may see. The carrier kernel flags a
   * position (relative to the block anchor, the scene origin here) or a velocity component
   * above the largest single-precision value as unrepresentable, but still writes the carrier,
   * and the flag is read only by a later block, so such a value gives a corrupted dwell that
   * execute() reports as a success. The typed checks therefore refuse, at the field that sets
   * it:
   * - a velocity component above the speed of light in magnitude (kSpeedBound): knot
   *   velocities (given or derived), the mean velocity of each knot interval, plain targets'
   *   velocities, motion models' velocities and speeds, and the composed velocity of a target
   *   on a body. A cubic Hermite interpolant then stays within 3.5 kSpeedBound per component,
   *   far below single precision;
   * - a position component above half the largest single-precision value (kPositionBound), so
   *   the difference of two positions stays representable: knot positions, plain targets'
   *   positions over the dwell, and every motion model's position over the dwell.
   */
  inline constexpr double kSpeedBound = 299792458.0;
  inline constexpr double kPositionBound = 1.7014117331926443e38;  // FLT_MAX / 2
  /// @}

  /// @{
  /** Owned copies of the public parts: the lists live in vectors, the spans are left empty. */
  struct TimingData {
    Timing value;
    std::vector<std::int64_t> transmission_ids;
    std::vector<double> pri_pattern_s;
    std::vector<double> pulse_times_s;  ///< explicit transmit times, or empty
  };

  struct WaveformData {
    Waveform value;
    std::vector<Complex> chips;
  };

  struct PatternData {
    AntennaPattern value;
    std::vector<double> azimuth_rad, elevation_rad;
    /**
     * A table's fields, shared and immutable: a field reaches 256 MiB, and every dwell copies
     * the configuration. Storage is never written after it is made: an antenna update installs
     * new storage (or, for a grid equal bit for bit to the applied or pending one, shares that
     * one's), and the old storage goes when the last configuration copy holding it does. So
     * two copies of one configuration share their grids, and two patterns whose field
     * pointers differ were given grids that differ (see own_antenna).
     */
    std::shared_ptr<const std::vector<Complex>> field_h, field_v;
  };

  struct AntennaData {
    PatternData transmit, receive;
    bool has_array = false;
    std::vector<Vec3> rx_offsets_body_m;
    std::optional<Vec3> tx_offset_body_m;
    std::vector<Vec3> tx_offsets_body_m;  ///< several transmit antennas (TDM-MIMO), or empty
    std::optional<std::array<Complex, 2>> nominal_rx_jones;
  };

  struct RampData {
    Ramp value;
    std::vector<std::int64_t> tx_sequence;
    std::vector<double> ddm_doppler_offsets, ddm_initial_phase_rad;
    std::shared_ptr<const std::vector<double>> ddm_phase_codes_rad;

    bool ddm() const noexcept { return !ddm_doppler_offsets.empty() || ddm_phase_codes_rad; }
  };

  struct ReceiverData {
    Receiver value;
    std::vector<double> phase_rad;
    std::string source_id, correction_id;
    std::vector<Complex> blanks_s;
  };

  struct TrajectoryData {
    Epoch reference{};
    std::vector<double> times_s;
    std::vector<Vec3> position_m, velocity_m_s;
    std::vector<Quat> attitude;
  };

  struct PlatformData {
    std::int64_t entity_id = 1;
    /// Its index in SimulatorConfig::platforms (0 when none was given): bistatic paths name it.
    std::size_t index = 0;
    TrajectoryData trajectory;  ///< no knots: static at the origin, unless `motion`
    /// The motion model it moves by (an index into ConfigData::motions), without knots.
    std::optional<std::size_t> motion;
  };

  /**
   * A file a mesh or a seakeeping model reads, as setup() found it: its typed field, absolute path,
   * size, modification time and inode.
   */
  struct MeshFile {
    std::string field, path;
    std::uintmax_t size = 0;
    std::int64_t modified_ns = 0;
    std::uintmax_t inode = 0;
  };

  /**
   * A file's size, modification time and inode (a file replaced by another of the same size and
   * time is still seen); false when it is not a regular file (meshes.cpp).
   */
  bool file_stamp(const std::string& path,
                  std::uintmax_t& size,
                  std::int64_t& modified_ns,
                  std::uintmax_t& inode);
  /**
   * The attitude of knots `path` at `offset_s` seconds after `epoch`, as the sampled models
   * slerp it (check.cpp); false outside the knots or without one attitude per knot.
   */
  bool knot_attitude_at(const TrajectoryData& path, Epoch epoch, double offset_s, Quat& out);
  /** `path` made absolute against the working directory; empty stays empty (meshes.cpp). */
  std::string absolute_path(std::string_view path);

  /**
   * One motion model: its value with the spans left empty, the terms and the knots owned, and a
   * seakeeping model's RAO file (absolute path, as setup() found it).
   */
  struct MotionData {
    MotionModel value;
    /// The oscillation's terms, in the order surge, sway, heave, roll, pitch, yaw.
    std::array<std::vector<Sinusoid>, 6> terms;
    TrajectoryData trajectory;         ///< sampled: the knots
    std::optional<MeshFile> rao_file;  ///< seakeeping with method rao: its RAO file
  };

  struct TargetData {
    TargetTrajectory value;
    std::vector<Vec3> position_m, velocity_m_s;
  };

  struct TargetsData {
    Epoch reference{};
    std::vector<double> times_s;
    std::vector<TargetData> targets;
    std::vector<PlainTarget> plain;  ///< plain targets, after the trajectory targets
  };

  struct ClutterRegionData {
    ClutterRegion value;
    std::vector<std::array<double, 2>> polygon;
    std::vector<double> grazing_deg, sigma0_db;
  };

  struct ClutterData {
    std::int64_t max_patches = 0;
    std::vector<ClutterRegionData> regions;
    /// Distinct for every own_clutter() copy and kept by its copies: what a cached verdict of
    /// clutter_clear_of was computed for.
    std::uint64_t serial = 0;
  };

  /** Terrain: its value with layers_import and objects left empty, the directory and objects owned.
   */
  struct TerrainData {
    Terrain value;
    std::string layers_import;  ///< the layer directory to import (absolute), or empty
    std::vector<TerrainObject> objects;
    /** layers.json and every file it lists, as setup() stamped them (check_terrain). */
    std::vector<MeshFile> layer_files;
  };

  /** The sea: its value with the cascade and hulls left empty, and both owned. */
  struct SeaData {
    Sea value;
    std::vector<SeaTile> cascade;  ///< the explicit FFT tiles, or none
    std::vector<std::size_t> hulls;
  };

  /**
   * The wakes: their value with the vessels left empty, the vessels owned, and each vessel's
   * mesh id (its mesh's MeshSource::id, 0 when absent), which keys its overrides in the model.
   */
  struct WakesData {
    Wakes value;
    std::vector<WakeVessel> vessels;
    std::vector<std::int64_t> mesh_ids;
  };

  /**
   * One mesh: its value with the paths left empty, the paths owned (absolute), the files as
   * setup() read them, and, for a mesh with method po or sbr, the bounding sphere of its tiles in
   * mesh coordinates as the mechanism plans it (the center of the box of the tile centroids and
   * the largest distance from it, diffuse tiles' corners included).
   */
  struct MeshData {
    Mesh value;
    std::string obj, materials, material_map, table;
    std::vector<MeshFile> files;
    bool sphere = false;
    Vec3 center_m{};
    double radius_m = 0;
    /**
     * A table mesh's host copy (complex_scene::LoadedTable) and device copy
     * (complex_scene::DeviceTable), taken by setup() and held while this configuration is: the
     * complex scene's caches share a copy only while something holds it, so without these every
     * rebuilt pipeline would upload the table again (the old pipeline is released before the new
     * one is prepared). Type-erased so this header needs no complex-scene include; null for
     * other methods and in builds without the complex scene.
     */
    std::shared_ptr<const void> table_host, table_device;
  };

  /**
   * The whole configuration of one dwell. SimulatorImpl::next_config (simulator.cpp) fills
   * every member by name: a new member must be added there too. `mode`, `domain`, `ramp`,
   * `clutter`, `motions`, `sar`, `terrain`, `sea`, `meshes`, `mesh_scene` and `wakes` come from
   * setup() only (`capacity` too, though fit_capacity may raise it); `ramp` is copied in
   * the fmcw mode only, `sar` in the sar mode with the frequency domain only (otherwise it keeps
   * its defaults).
   *
   * The geometry: without `receiver_platform` the radar is monostatic on `platform`; with it
   * the radar is bistatic, `platform` the transmitter (the transmit pattern and transmit offset
   * ride its body) and `receiver_platform` the receiver (the receive pattern and receive
   * offsets ride its body). Each antenna side is steered by its own beam.
   */
  struct ConfigData {
    Mode mode = Mode::pulse_doppler;
    SampleDomain domain = SampleDomain::time;
    RampData ramp;
    TimingData timing;
    WaveformData waveform;
    AntennaData antenna;
    ReceiverData receiver;
    PlatformData platform;
    std::optional<PlatformData> receiver_platform;  ///< present: bistatic
    SceneOptions scene;
    Advanced advanced;
    Beam transmit_beam, receive_beam;
    TargetsData targets;
    Epoch epoch{};  ///< start of the first dwell; the run context's clock origin
    std::optional<ClutterData> clutter;   ///< land clutter, or none
    std::vector<MotionData> motions;      ///< the motion models (bodies), or none
    SarCollection sar;                    ///< SAR in the frequency domain
    std::optional<TerrainData> terrain;   ///< terrain and vegetation, or none
    std::optional<SeaData> sea;           ///< the ocean surface and sea clutter, or none
    std::vector<MeshData> meshes;         ///< the meshes, or none
    std::optional<MeshScene> mesh_scene;  ///< the scene over the scene meshes, or none
    std::optional<WakesData> wakes;       ///< the vessel wakes over the sea, or none
    /// Resolved: 0 replaced by the configured pulse count and code length (own_config).
    Capacity capacity;
  };

  /** Whether `config` has a sea with its clutter: the sea then scatters. */
  inline bool sea_scatters(const ConfigData& config) noexcept {
    return config.sea && config.sea->value.clutter.has_value();
  }

  /** Whether `config` is SAR in the frequency domain (the stepped-frequency timeline). */
  inline bool frequency_domain(const ConfigData& config) noexcept {
    return config.mode == Mode::sar && config.domain == SampleDomain::frequency;
  }
  /// @}

  /**
   * Whether the scene of `config` is built in the scenario's plain form (targets with a
   * position and a constant velocity, some riding motion models as bodies): when it has a
   * plain target. Otherwise it is the trajectory form (every target on the shared knot grid,
   * no body bound). In the plain form each trajectory target rides a sampled body of its own.
   */
  bool plain_scene(const ConfigData& config) noexcept;

  /**
   * Whether the dwell evaluates motion model `index` of `config`: a body bound to the plain
   * scene (every model in the plain form), a platform's motion, a model that poses a mesh
   * (Mesh::kinematics; a wake vessel's too), or the base of one it evaluates.
   */
  bool motion_queried(const ConfigData& config, std::size_t index);

  /// @{
  /**
   * Check one public part and copy it. A refusal fills `error` (path in the caller's terms,
   * starting with `path`) and leaves `out` unchanged. The timing and the waveform are checked
   * and copied under the rules of `mode` and `domain`: in the fmcw mode the timing's
   * first_window 0 is copied as 1, and the waveform's family fields are neither checked nor
   * copied; in the frequency domain the timing has no sample rate or delay and no staggered or
   * jittered pulses, and the waveform family may be ideal_fd but not gaussian.
   *
   * Once the checks pass, the copy holds the defaults in the fields its selected family or
   * mode does not read and the pipeline tree does not carry: a waveform's fields its family
   * does not read, an antenna pattern's fields its type, family and polarization kind do not
   * read, the noise fields its mode does not read, the phase-error fields of the other mode,
   * and +0.0 for a -0.0 beam angle or jitter bound. Two parts that differ only there compare
   * equal, and build the same tree.
   *
   * own_antenna copies a table pattern's fields into new storage, except that a grid equal,
   * bit for bit (axes and fields), to the table of the same pattern (transmit or receive) of
   * one of `shared` shares that table's field storage instead; null entries are skipped.
   */
  Status own_timing(const Timing& in,
                    Mode mode,
                    SampleDomain domain,
                    TimingData& out,
                    config::Error& error) noexcept;
  Status own_waveform(const Waveform& in,
                      Mode mode,
                      SampleDomain domain,
                      WaveformData& out,
                      config::Error& error) noexcept;
  Status own_antenna(const Antenna& in,
                     AntennaData& out,
                     config::Error& error,
                     std::span<const AntennaData* const> shared = {}) noexcept;
  Status own_receiver(const Receiver& in, ReceiverData& out, config::Error& error) noexcept;
  Status own_beam(const Beam& in, Beam& out, config::Error& error) noexcept;
  /** As own_beam, naming the fields below `path` (such as "beam.transmit."). */
  Status own_beam(const Beam& in, const char* path, Beam& out, config::Error& error) noexcept;
  Status own_trajectory(const PlatformTrajectory& in,
                        const char* path,
                        TrajectoryData& out,
                        config::Error& error) noexcept;
  /** The targets; a plain target's body must index one of `motions` models. */
  Status own_targets(const TargetUpdate& in,
                     std::size_t motions,
                     TargetsData& out,
                     config::Error& error) noexcept;
  /**
   * The whole setup configuration, with the first dwell's targets (SimulatorConfig::targets,
   * none when absent, as own_targets checks and copies an update) and beams
   * (SimulatorConfig::beam, as own_beam checks each side, "beam.transmit." and "beam.receive.").
   * The platforms: none or one monostatic platform is monostatic; exactly one transmitter and
   * one receiver with distinct entity IDs is bistatic. Any other roles or a repeated entity ID
   * are refused with invalid_argument (path "platforms[i].role" or "platforms[i].entity_id"),
   * three or more platforms with not_supported (path "platforms"). Its capacity is checked
   * against the configured timing and waveform ("capacity.max_pulses", "capacity.max_chips")
   * and resolved, and advanced.pulses_per_block against the configured pulses.
   */
  Status own_config(const SimulatorConfig& in, ConfigData& out, config::Error& error) noexcept;
  /**
   * The land clutter part (clutter.cpp): every number finite and every kind an enumerator, then
   * the land clutter model's own reading of the values (land_clutter::parse_clutter on the
   * model params clutter_section writes), its refusal named at the typed part ("clutter" plus
   * the model's path below its params, such as "clutter.regions[0].wind_mps"). What depends
   * on the carrier, the waveform or the patch lattice is left to the pipeline (see
   * typed_pipeline_path).
   */
  Status own_clutter(const LandClutter& in, ClutterData& out, config::Error& error) noexcept;
  /**
   * The terrain part (terrain.cpp): every number finite and every kind an enumerator, then the
   * terrain models' own reading of the values (terrain::resolve_surface_params and
   * terrain::read_clutter_settings on the params terrain_section writes), a refusal named at the
   * typed field the model's message names ("terrain.surface.spacing_m",
   * "terrain.clutter.canopy_layers"). The layer directory is made absolute and must be
   * layers_readable ("terrain.surface.layers_import", invalid_argument); its manifest and listed
   * files are stamped into layer_files, which check_terrain compares at every execute(). What
   * depends on the layer grid, the waveform or the platform (the region on the grid and inside the
   * surface, a patch spacing that divides the layer spacing, the automatic rules) is the pipeline's
   * (see typed_pipeline_path).
   */
  Status own_terrain(const Terrain& in, TerrainData& out, config::Error& error) noexcept;
  /**
   * The sea part (sea.cpp): every number finite and the epoch at or above 0, then the sea
   * models' own factories on the host (curf.ocean_surface.sea's, which reads its params and
   * plans its FFT cascade, and curf.sea_clutter.ocean's, which reads its params and lays out
   * its patches) on the params sea_section writes, a refusal named at the typed field the
   * model's message names ("sea.surface.region.extent_m", "sea.clutter.patch_spacing_m"); and,
   * with the clutter, a wind above 0 ("sea.surface.overrides.wind_speed_mps"), as the clutter
   * requires when it is prepared. The clutter is read with frequency_hz, or the carrier
   * `carrier_hz` when it has none, and the rules that need the waveform or the timing are
   * check_sea's.
   */
  Status own_sea(const Sea& in, double carrier_hz, SeaData& out, config::Error& error) noexcept;
  /**
   * The meshes and their scene (meshes.cpp), on a configuration whose other parts are owned:
   * every number finite and every kind an enumerator, the placements and hulls against the
   * motions, the terrain objects and the sea, then the complex-scene models' own reading of the
   * params mesh_sections writes (curf.complex_scene.mesh, which reads the files with its
   * loaders, and the solver settings of po, sbr and scene_sbr), a refusal named at the typed
   * field the model's message names. The paths are made absolute and the files' sizes and
   * modification times recorded. not_supported ("meshes", "mesh_scene", "sea.hulls") in a build
   * without the complex scene. Fills config.meshes and config.mesh_scene.
   */
  Status own_meshes(const SimulatorConfig& in, ConfigData& config, config::Error& error) noexcept;

  /**
   * The wakes (wakes.cpp), on a configuration whose meshes are owned: a sea
   * ("wakes", invalid_argument without SimulatorConfig::sea); each vessel's mesh an index into
   * the meshes, each at most once, whose mesh id no other vessel's mesh has
   * ("wakes.vessels[j].mesh"); every number finite and every kind an enumerator; then the wake
   * model's own reading of the params wakes_section writes (curf::wake::read_wake_parameters:
   * the wake's keys, then each vessel's overrides alone), a refusal named at the typed field the
   * model's message names ("wakes.max_age_s", "wakes.vessels[j].initial_width_m"); and a vessel
   * with film_yield_mol_m2 but no bubble_source_m while a film component is on, which the model
   * refuses when it is prepared ("wakes.vessels[j].film_yield_mol_m2"). Fills config.wakes.
   * The not_supported refusal of vessels in a build without the complex scene is
   * own_config's, before the meshes are owned.
   */
  Status own_wakes(const SimulatorConfig& in, ConfigData& config, config::Error& error) noexcept;

  /**
   * The scenario's `wakes` section of `wakes`: the keys each set field gives (the components,
   * all four, when one is off; kelvin_refinement when one of its levels is set), and `vessels`,
   * each vessel's mesh named `m<i>` and its overrides that are set. Throws std::bad_alloc.
   */
  ParamTree wakes_section(const WakesData& wakes);

  /**
   * The typed field a wake model's refusal message names: "curf.wake.vessels <key> ..." as
   * "wakes.<key>" ("wakes.frozen_epoch" for frozen_epoch_gps_ns), "curf.wake.vessels vessels
   * <key> ..." as "wakes.vessels"; `fallback` when the message names no field of the typed part.
   */
  std::string wake_field(std::string_view message, std::string_view fallback);

  /**
   * The seakeeping models (seakeeping.cpp), on a configuration whose motions, sea and meshes are
   * owned: a sea for each (SimulatorConfig::sea, "motions[i]"); the RAO file made absolute and
   * stamped ("motions[i].seakeeping.rao_path"); the model's own reading of the params
   * seakeeping_entry writes (the registered factory of curf.simulation.platform.seakeeping:
   * its schema, its hull and its RAO file), a refusal named at the typed field the model's
   * message names ("motions[i].seakeeping.hull.damping_ratio"); a mesh on a seakeeping model
   * whose MeshBody::rotation_center_m is not the hull's center of gravity
   * ("meshes[j].body.rotation_center_m"); and a sea without clutter that nothing reads
   * ("sea.clutter"), or whose hulls or wakes nothing reads ("sea.hulls", "wakes").
   */
  Status own_seakeeping(const SimulatorConfig& in,
                        ConfigData& config,
                        config::Error& error) noexcept;

  /**
   * The scenario's `kinematics` entry of seakeeping model `motion` (base m<base>): its type,
   * base, the method, hull, RAO file and step that are set. Throws std::bad_alloc.
   */
  ParamTree seakeeping_entry(const MotionData& motion);

  /**
   * The typed field below "motions[i].seakeeping" that a seakeeping model's refusal message
   * names ("seakeeping hull.length_m must ..." as ".hull.length_m"), or empty.
   */
  std::string seakeeping_field(std::string_view message);

  /**
   * The rules the seakeeping models add between parts, at setup() and every execute(): each
   * RAO file as setup() found it ("motions[i].seakeeping.rao_path").
   */
  Status check_seakeeping(const ConfigData& config, config::Error& error) noexcept;

  /**
   * The seconds before and after the queried instants of a dwell (DwellTiming::first_query_s
   * and last_query_s) that seakeeping model `motion` reads its base over when its pipeline is
   * prepared: its response table's span, with the spin-up of SeakeepingMethod::wave_follower
   * (max(5, 1.1 / least damping ratio) times the longest natural period, the periods derived
   * from the metacentric heights as the model derives them) and two steps before the dwell
   * (plus a negative sample delay), and after it twice the receive span, one second and three
   * steps (the table's last row lies up to a step past the model's last instant). Conservative
   * by about one receive span and one step after the dwell.
   */
  void seakeeping_margins(const ConfigData& config,
                          const MotionData& motion,
                          double& before_s,
                          double& after_s) noexcept;

  /**
   * The receive span of a window of `config`, s: its samples after the window's time
   * (sample_delay_s plus samples / sample_rate_hz, at least 0); 0 in the frequency domain.
   */
  double receive_span(const ConfigData& config) noexcept;

  /** Register curf.wake.vessels (the wake model library linked into the library). */
  Status register_wakes(Registry& registry) noexcept;

  /** Whether the complex scene's ray tracer and solvers (PO, SBR, scene) are built in: a build
   *  with OptiX. */
  bool complex_scene_available() noexcept;

  /** Whether scatterer-table meshes (method table) run: every build with the complex-scene
   *  models, with or without the OptiX headers. */
  bool scatterer_tables_available() noexcept;

  /** Register the complex-scene models; not_supported without them. */
  Status register_complex_scene(Registry& registry) noexcept;
  /// @}

  /**
   * The scenario's `meshes` and `mesh_scene` sections of `config` (mesh i `m<i>`, its hulls and
   * objects named as terrain_section and sea_section name them). Throws std::bad_alloc.
   */
  void mesh_sections(const ConfigData& config, ParamTree& root);

  /**
   * The rules the meshes add between parts, at setup() and every execute(): no history pulses or
   * ramps; and every file a mesh reads as setup() found it (its size, modification time and
   * inode; invalid_argument at its field). Success without meshes. A carrier update needs no
   * new reading of the materials: they take every positive frequency.
   */
  Status check_meshes(const ConfigData& config, config::Error& error) noexcept;

  /**
   * The typed part a scenario key of the meshes names ("$.meshes.m<i>..." as "meshes[i]...",
   * "$.mesh_scene..." as "mesh_scene...", "$.terrain.objects.o<i>..." as "terrain.objects[i]...",
   * "$.sea.hulls[j]" as "sea.hulls[j]"), or empty.
   */
  std::string mesh_scenario_path(std::string_view path, const ConfigData& config);

  /**
   * The typed part a pipeline path of a mesh, mesh_scene or terrain object model names, for a
   * refusal of the composer (see typed_pipeline_path), or empty.
   */
  std::string mesh_pipeline_path(std::string_view path,
                                 const ConfigData& config,
                                 std::string_view message);

  /**
   * The terrain of `terrain` as the scenario's `terrain: {surface, clutter}` section, whose two
   * parts are the params of curf.terrain.surface and curf.terrain.clutter: the fields the
   * typed structs always hold are written, each optional field only when set, and
   * layers_import only when not empty (the components only when one is off, then all five).
   * Throws std::bad_alloc.
   */
  ParamTree terrain_section(const TerrainData& terrain);

  /**
   * Whether the layer directory `directory` can be imported as far as the host can tell before
   * the pipeline reads it: it holds the manifest layers.json, the manifest is a JSON object, and
   * every file it lists (each layer's `file`, and the instance table's) is a readable regular
   * file. False with `message` otherwise. A file the model cannot read when it prepares fails
   * the pipeline with io_error, which a refusal here forestalls. With `stamps`, appends the
   * manifest's and each listed file's stamp (file_stamp, field "terrain.surface.layers_import").
   * Throws std::bad_alloc.
   */
  bool layers_readable(const std::string& directory,
                       std::string& message,
                       std::vector<MeshFile>* stamps = nullptr);

  /**
   * The rules terrain adds between parts, on a configuration with terrain: the carrier in the
   * terrain models' C band [4, 8) GHz or X band [8, 12) GHz ("waveform.carrier_hz",
   * invalid_argument); a polarized capability on the transmit or receive antenna (a polarized or
   * table antenna, or an analytic pattern its mounting or its side's beam tilts; "antenna",
   * invalid_argument); advanced.pulses_per_block at most clutter.max_block_rows
   * ("advanced.pulses_per_block", invalid_argument); footprint_radius_m in the frequency domain
   * only ("terrain.clutter.footprint_radius_m", not_supported); and the layer directory: its
   * manifest and listed files as setup() stamped them, then layers_readable
   * ("terrain.surface.layers_import", invalid_argument). Success without terrain.
   */
  Status check_terrain(const ConfigData& config, config::Error& error) noexcept;

  /**
   * The typed field a terrain model's refusal message names: "terrain <key> ..." of the surface
   * as "terrain.surface.<key>", "terrain clutter <key> ..." of the clutter as
   * "terrain.clutter.<key>" ("terrain.clutter.region" for the region); `fallback` when the
   * message names no field of the typed part.
   */
  std::string terrain_field(std::string_view message, std::string_view fallback);

  /**
   * The sea of `sea` as the scenario's `sea: {surface, clutter}` section, whose two parts are
   * the params of curf.ocean_surface.sea and curf.sea_clutter.ocean without the keys the
   * scenario derives: each optional field only when set (overrides, region and second_order
   * only when one of their values is, the cascade only when not empty, the components only when
   * one is off, then all five), and the surface's epoch_gps_ns as OceanSurface::epoch, else
   * `origin` when it is set and not `epoch` (a dwell after the first, whose own epoch is the
   * scenario's default). Throws std::bad_alloc.
   */
  ParamTree sea_section(const SeaData& sea, Epoch epoch, std::optional<Epoch> origin);

  /**
   * The rules a sea adds between parts, on a configuration with a sea: no history pulses
   * ("timing.history_pulses"); the carrier in the clutter's C band [4, 8) GHz or X band [8, 12)
   * GHz, and within 1% of clutter.frequency_hz when that is set ("waveform.carrier_hz"); a
   * polarized capability on the transmit or receive antenna (a polarized or table antenna, or an
   * analytic pattern that its mounting or its side's beam pitches or rolls; "antenna"); each
   * invalid_argument. Success without a sea.
   */
  Status check_sea(const ConfigData& config, config::Error& error) noexcept;

  /**
   * The typed field a sea model's refusal message names: "ocean surface <key> ..." of the
   * surface as "sea.surface.<key>" ("sea.surface.cascade" for the cascade's messages), "sea
   * clutter <key> ..." of the clutter as "sea.clutter.<key>" ("sea.clutter.region" and its
   * origin_m or extent_m for the region); `fallback` when the message names no field of the
   * typed part.
   */
  std::string sea_field(std::string_view message, std::string_view fallback);

  /**
   * The block size of a dwell of `config` with a sea: Advanced::pulses_per_block, or the
   * smaller of the pulses and 16 (the scenario's default with a sea) when that is 0. It is the
   * clutter's max_block_rows.
   */
  std::int64_t sea_block(const ConfigData& config) noexcept;

  /**
   * Whether the pipeline of `config` binds the point mechanism: always, except for a terrain
   * or sea scene without targets, whose scatter stage binds the terrain clutter or the sea
   * clutter alone (as the scenario does).
   */
  bool points_bound(const ConfigData& config) noexcept;

  /**
   * The most pulses one block of `config` may hold: 512, with terrain the smaller of 512 and
   * clutter.max_block_rows (the terrain clutter refuses a block with more transmit rows), and
   * with a sea its block size (sea_block).
   */
  std::int64_t block_limit(const ConfigData& config) noexcept;

  /**
   * The land clutter of `clutter` as the scenario's `clutter` section (model_form false: a
   * preset as its name) or as the model params curf.land_clutter.clutter takes (model_form
   * true: a preset as {preset: name}). A wind of 0 and an automatic spacing are left out, the
   * seed is always written. Throws std::bad_alloc.
   */
  ParamTree clutter_section(const ClutterData& clutter, bool model_form);

  /**
   * What the land clutter model refuses per block for a transmitter that stands still at the
   * points `transmitters` (the transmit phase centers): a transmitter within half a patch
   * spacing of a region's patch centers, and a sigma0 table region whose grazing span over its
   * patch centers leaves the table. Computed with the model's own functions (the regions as
   * land_clutter::parse_clutter reads them, the spacing as the model derives it from
   * `config`'s waveform, the patch lattice, its bounds and the grazing check). False with the
   * typed path of the region and a message when one is refused; true when none is, and when
   * the pipeline itself refuses the values (an automatic spacing without bandwidth, a preset
   * outside its band, a patch total above max_patches), which the configure step names.
   * Throws std::bad_alloc.
   */
  bool clutter_clear_of(const ConfigData& config,
                        std::span<const Vec3> transmitters,
                        std::string& path,
                        std::string& message);

  /**
   * The last verdict of clutter_clear_of and what it depends on: the clutter part (by its
   * serial), the transmit phase centers, the carrier and the waveform's bandwidth. An unchanged
   * dwell takes the verdict without rebuilding the model's params or enumerating the lattice.
   */
  struct ClutterVerdict {
    bool valid = false;
    std::uint64_t serial = 0;
    std::vector<Vec3> transmitters;
    double carrier_hz = 0, bandwidth_hz = 0;
    bool clear = true;
    std::string path, message;
  };

  /** clutter_clear_of through `cache`, which it reads and refreshes. Throws std::bad_alloc. */
  bool clutter_clear_of(const ConfigData& config,
                        std::span<const Vec3> transmitters,
                        std::string& path,
                        std::string& message,
                        ClutterVerdict& cache);

  /// @{
  /**
   * The paths of a bistatic platform's fields, by its index in SimulatorConfig::platforms:
   * "platforms[i].trajectory." (the trajectory's fields follow) and
   * "platforms[i].trajectory.times" (its knots for coverage). Only indices 0 and 1 occur.
   */
  const char* trajectory_path(std::size_t index) noexcept;
  const char* coverage_path(std::size_t index) noexcept;
  /// @}

  /**
   * The pattern-to-body mounting `mounting` turned by `beam`: azimuth about +z, then elevation
   * toward +z (a negative rotation about +y), after the mounting. A zero angle contributes no
   * factor, so an unsteered axis keeps exact zeros. The pipeline writes this value into the
   * antenna's pattern_to_body.
   */
  Quat steered(const Quat& mounting, const Beam& beam) noexcept;

  /**
   * Whether the antenna model takes `mounting` (as written into pattern_to_body) as tilting a
   * scalar pattern, which makes it polarized: normalized as the model normalizes it, it is not
   * the identity and its x or y component is nonzero (a pitch or a roll).
   */
  bool tilted(const Quat& mounting) noexcept;

  /**
   * One kind of scene content as the bistatic rule sees it: whether a configuration has it,
   * whether it supports the bistatic geometry, and the typed part that sets it.
   */
  struct ContentRule {
    bool present = false;
    bool bistatic = false;
    const char* path = "";
  };

  /**
   * The typed path of the first present content of `rules` that does not support the bistatic
   * geometry, or null when every present one does.
   */
  const char* refused_in_bistatic(std::span<const ContentRule> rules) noexcept;

  /** refused_in_bistatic over the scene content of `config` (pipeline.cpp's table). */
  const char* bistatic_content_refusal(const ConfigData& config) noexcept;

  /**
   * Rules that relate several parts. The geometry first: bistatic in Mode::pulse_doppler only,
   * with scalar antennas (no polarized or table type, and no analytic pattern that its mounting
   * or its side's beam tilts, as `steered` and `tilted` compute it), no STC and only content
   * that supports it (not_supported). Then by mode: pulse-Doppler and SAR (the sar mode without a
   * receive array and without history pulses, staggered PRI with history, jitter against the
   * PRIs), FMCW (the ramp schedule against the timing, the transmit sequence against the
   * pulses and the array's transmit antennas, history ramps in one block and within each ramp,
   * no STC, no delay sampling other than automatic), and every mode (phase-error table length,
   * block size against pulses, several transmit antennas in fmcw only, the direct path with
   * every receive element away from the transmit antennas), and land clutter's per-block
   * geometry rules for a monostatic platform that stands still (clutter_clear_of). invalid_argument
   * or not_supported with `error`. The direct path is refused in a bistatic geometry when a receive
   * phase center falls on a transmit one while both platforms stand still (their positions may
   * differ when the offsets bring the centers together), or while both move on the same trajectory
   * or by the same motion model (or two equal linear or track models). A target that stands still
   * exactly on a transmit or receive phase center of platforms that stand still is refused at the
   * target outside the frequency domain (its leg would have zero length). With terrain,
   * check_terrain's rules follow.
   */
  Status check_combination(const ConfigData& config,
                           config::Error& error,
                           ClutterVerdict* cache = nullptr) noexcept;

  /// @{
  /**
   * The FMCW ramp law of `ramp` and its schedule under `timing`, resolved by the functions the
   * FMCW waveform and the dechirped timeline call (radio::prepare_fmcw_chirp and
   * radio::prepare_fmcw_schedule) with the values the scenario gives them: the ramp interval
   * 1 / prf_hz (a triangle's pair interval 2 / prf_hz), the triangle's support L and authoring
   * rate, and the first ramp ID 0 (a ramp's
   * start depends only on its index). invalid_argument when the models would refuse them.
   */
  Status fmcw_chirp(const RampData& ramp, radio::FmcwChirp& out) noexcept;
  Status fmcw_schedule(const RampData& ramp,
                       const TimingData& timing,
                       radio::FmcwSchedule& out) noexcept;
  /**
   * The end of an FMCW dwell of `schedule` whose last ramp starts at `last_start_s`: one ramp
   * interval later for a sawtooth (the timeline's last window edge), the start the next pair
   * would have, origin_s + pairs x period, for a triangle.
   */
  double fmcw_end(const radio::FmcwSchedule& schedule, double last_start_s) noexcept;
  /// @}

  /**
   * Whether the monostatic platform of `config` stands still with a fixed attitude (no knots, or
   * knots of one position, zero velocity and one attitude, or a motion model without motion);
   * its position and normalized attitude then go to `position` and `attitude`. False in the
   * bistatic geometry.
   */
  bool platform_stationary(const ConfigData& config, Vec3& position, Quat& attitude) noexcept;

  /**
   * Raise the scene capacities to fit the targets and every platform's knots,
   * capacity.max_pulses to fit timing.pulses and capacity.max_chips to fit the code's length:
   * the larger of the need and twice the old (the pulse capacity at most 2^31-2 -
   * timing.history_pulses, the chip capacity at most 2^31-1). For a Barker code the chip
   * capacity is 13 at most, lowered to it when larger.
   */
  void fit_capacity(ConfigData& config) noexcept;

  /**
   * The length of the waveform's code: the chips (phase_code), chip_count (barker,
   * polyphase) or 13 (barker13); 0 for a family without chips.
   */
  std::int64_t code_length(const WaveformData& waveform) noexcept;

  /** Knots the pipeline reserves per trajectory: scene.max_knots, at least 1. */
  std::int64_t knot_capacity(const ConfigData& config) noexcept;

  /// @{
  /**
   * Dwell timing, identity, shape and coverage (dwell.cpp): the rules that depend on the mode,
   * each a switch on ConfigData::mode; pulse_doppler and sar (time domain) share one
   * implementation, fmcw has its own. `config` supplies the mode and the parts only setup()
   * sets; `timing` is the timing part of the dwell in question (the pending one, for
   * next_dwell()).
   *
   * The timing of one collection as the timeline generates it, and the instants it queries.
   * Times are seconds after the collection epoch, computed with the timeline's arithmetic.
   */
  struct DwellTiming {
    /// End of the dwell: the next nominal pulse time; fmcw: N ramp intervals (sawtooth) or N / 2
    /// pair periods (triangle), after ramp.origin_s when it is positive (always above 0).
    double end_s = 0;
    std::int64_t end_ns = 0;   ///< end_s rounded to the nearest nanosecond
    double first_query_s = 0;  ///< earliest nominal transmit time (fills first) minus jitter
    double last_query_s = 0;   ///< latest nominal transmit time plus jitter
    /// How far the next dwell's IDs move: max(T), the largest base ID (pulse_doppler and sar:
    /// fill IDs included; fmcw: the last ramp's base ID first_window + pulses - 1).
    std::int64_t step = 0;
  };
  /**
   * The dwell timing of `timing` under `config`'s mode. invalid_argument when its length is not
   * representable or it has no pulse, work_limit when its IDs overflow.
   */
  Status dwell_timing(const ConfigData& config,
                      const TimingData& timing,
                      DwellTiming& out) noexcept;

  /**
   * The nominal transmission ID of each pulse of `config` plus `offset`, into `out`: what the
   * gather step expects in each window's NominalTx. Throws std::bad_alloc.
   */
  void receive_ids(const ConfigData& config, std::int64_t offset, std::vector<std::int64_t>& out);

  /**
   * The end of a dwell whose pulses have the explicit transmit times `times_s` (seconds after
   * its start), as the timeline computes it for explicit times: last + (t1 - t0) when every
   * interval is within 64 ulp of the first (two or more pulses), otherwise last +
   * sample_delay_s + samples x (1 / sample_rate_hz), with the sample count as an int32. False
   * when there is no time, or the end is not finite or beyond 2^32 s.
   */
  bool explicit_end(std::span<const double> times_s,
                    double sample_delay_s,
                    std::int64_t samples,
                    double sample_rate_hz,
                    double& end_s) noexcept;

  /**
   * Whether the explicit transmit times `times_s` are uniform as the timeline reads them: two
   * or more, the first interval finite and above 0, and every interval within 64 ulp of it
   * (scaled by the larger time or the interval). `pri_s` receives the first interval.
   */
  bool uniform_times(std::span<const double> times_s, double& pri_s) noexcept;

  /**
   * The identity of one dwell: its epoch, collection ID and ID offset. For pulse_doppler and
   * sar the pipeline is configured with the base IDs plus `id_offset`
   * (transmission_id_offset); for fmcw with the first window (first ramp ID) moved by
   * `id_offset` (DwellShape::first_window). `motion_origin` is the start of the first dwell
   * after setup(), where a re-armed pipeline keeps every motion clock: the land clutter's
   * internal motion, the reference epoch of a motion model without its own (the platform's
   * model and the bodies) and the plain scene's anchor. A pipeline built for a dwell whose
   * epoch differs from it pins each of them to it (the clutter's
   * motion_reference_epoch_gps_ns, the models' reference_epoch_gps_ns, the scene's
   * epoch_gps_ns), so the motion continues instead of restarting. Absent: the dwell's own
   * epoch.
   */
  struct DwellIdentity {
    Epoch epoch{};
    std::int64_t collection_id = 1;
    std::int64_t id_offset = 0;
    std::optional<Epoch> motion_origin;
  };

  /**
   * The motion reference of model `motion` in dwell `identity`: its own reference, else the
   * motion origin (the first dwell's start), else the dwell's epoch.
   */
  Epoch motion_reference(const MotionData& motion, const DwellIdentity& identity) noexcept;

  /**
   * The shape of one dwell as its blocks deliver it: receive channels, windows (pulses or
   * ramps), samples per window, and the window index of its first window, which every block's
   * window_begin counts from: timing.first_window for pulse_doppler and sar, the first ramp ID
   * first_window + id_offset for fmcw.
   */
  struct DwellShape {
    std::int64_t channels = 0, windows = 0, samples = 0, first_window = 0;
  };
  /** The shape of the dwell `identity` of `config`. */
  DwellShape dwell_shape(const ConfigData& config, const DwellIdentity& identity) noexcept;

  /**
   * work_limit when the dwell's IDs (offset plus DwellTiming::step) or its collection ID would
   * overflow, so a later dwell can always continue the sequence by one step; fmcw keeps one
   * more ID to spare (the dechirped timeline needs first_window + ramps to be representable).
   * `path` receives the typed field to name: "timing.collection_id" for a spent collection
   * counter, otherwise the field that sets the IDs ("timing.transmission_ids", or
   * "timing.first_window" for fmcw).
   */
  Status check_identity(const ConfigData& config,
                        const DwellTiming& timing,
                        const DwellIdentity& identity,
                        const char*& path) noexcept;

  /** The identity of the dwell after `identity`, whose timing was `timing`. */
  DwellIdentity following(const DwellIdentity& identity, const DwellTiming& timing) noexcept;

  /**
   * invalid_argument unless the knots of every trajectory the dwell reads (the targets, each
   * platform: the monostatic one, or the transmitter and the receiver, and each sampled motion
   * model the dwell evaluates, path "motions[i].trajectory.times") cover every instant the
   * dwell at `start` queries: [start + first_query_s,
   * start + last_query_s], compared as exact instants (integer nanoseconds plus the double
   * seconds, without rounding), as the sampled motion and the point scene compare them.
   */
  /**
   * invalid_argument unless the knots of every sampled motion model a pipeline reads when it is
   * prepared cover what it reads (path "motions[i].trajectory.times"): the sampled models on the
   * base chain of each seakeeping model the dwell evaluates, over its response table
   * (seakeeping_margins around [start + first_query_s, start + last_query_s]), and those on the
   * motion chain of each wake vessel's mesh, over the dwell and its last window's receive span
   * and Wakes::max_age_s before it (the model checks the tracks over that span when it is
   * prepared; without max_age_s the history is the model's to check).
   * setup() runs it for the first dwell when the pipeline it prepares has such a model; every
   * execute() runs it after check_coverage, and so does setup() with SimulatorConfig::targets.
   */
  Status check_prepare_coverage(const ConfigData& config,
                                Epoch start,
                                const DwellTiming& timing,
                                config::Error& error) noexcept;

  Status check_coverage(const ConfigData& config,
                        Epoch start,
                        const DwellTiming& timing,
                        config::Error& error) noexcept;

  /**
   * invalid_argument unless every motion model the dwell `identity` evaluates
   * (motion_queried) has a finite pose (position, velocity, attitude and angular velocity) at
   * identity.epoch + first_query_s and identity.epoch + last_query_s, and every plain target a
   * finite position there, computed on the host from the models' own laws (a sampled model, or
   * an oscillation's sampled base, on its knot interval, with the interval's first attitude).
   * The path names the model ("motions[i]") or the target ("targets.plain[i]"). A pose that is
   * not finite would fail the dwell at run time. Every execute() runs it, and setup() for the
   * first dwell with SimulatorConfig::targets (as it runs check_coverage, check_fd_geometry and
   * check_mesh_geometry then).
   */
  Status check_motion_poses(const ConfigData& config,
                            const DwellIdentity& identity,
                            const DwellTiming& timing,
                            config::Error& error) noexcept;

  /**
   * Land clutter's per-block geometry rules (clutter_clear_of) for a monostatic platform that
   * turns in place (knots of one position and zero velocity, a changing attitude, a nonzero
   * transmit offset) in the dwell `identity`: the box of its transmit phase centers at every
   * transmit time of the dwell (fills, pulses or ramp starts), each attitude interpolated as
   * the sampled platform interpolates it (locate_knot, then its slerp), every transmit offset
   * at every time; with jitter, whose times are drawn, the box within the largest offset's
   * norm of the position on every axis. The box of the whole dwell holds every block's box.
   * check_combination checks a platform that stands still with a fixed attitude.
   */
  Status check_clutter_turning(const ConfigData& config,
                               const DwellIdentity& identity,
                               config::Error& error,
                               ClutterVerdict* cache = nullptr) noexcept;

  /**
   * The pose of motion model `index` of `config` at `offset_s` after the dwell `identity`'s
   * epoch, computed on the host with the model's law (motion.cpp, as check_motion_poses): its
   * position and its normalized attitude. A sampled model is evaluated on its knot interval
   * with the interval's first attitude.
   */
  void motion_pose(const ConfigData& config,
                   const DwellIdentity& identity,
                   std::size_t index,
                   double offset_s,
                   Vec3& position,
                   Quat& attitude);

  /// @{
  /**
   * SAR in the frequency domain (sar_fd.cpp). The stepped-frequency timeline declares, per
   * pulse, the scene reference point, the SRP Doppler (sar_afdop) and the delay support, and
   * the pipeline certifies the Doppler and every target's differential delay against the
   * geometry while the dwell runs; a value the geometry does not certify fails the dwell.
   *
   * The transmit time of each pulse of `config`'s dwell, seconds after its epoch, as the
   * timeline computes it: 0.0 + i x (1 / prf_hz), or the explicit pulse_times_s.
   */
  std::vector<double> fd_pulse_times(const ConfigData& config);

  /** The monostatic platform's phase center and velocity at one pulse. */
  struct FdPose {
    Vec3 position_m{}, velocity_m_s{};
  };

  /**
   * The platform's pose at each pulse of the dwell `identity` (fd_pulse_times), computed with
   * the functions the pipeline's platform model uses: knots through locate_knot and
   * hermite_knot (a knot's row exactly at a knot; velocities given, or derived by
   * derive_knot_velocities), a linear motion model by its law from its motion reference
   * (motion_reference), and the origin at rest without either; the same rows bit for bit,
   * since a SAR radar has no transmit or receive offset. invalid_argument when a pulse lies
   * outside the knots (with `pulse` set to it), not_supported for another motion model.
   * Throws std::bad_alloc.
   */
  Status fd_platform_poses(const ConfigData& config,
                           const DwellIdentity& identity,
                           std::vector<FdPose>& out,
                           std::size_t& pulse);

  /**
   * Whether the Simulator writes the timeline's sar_afdop of the dwell `identity` itself
   * instead of the scenario's values: the platform has knots, the pulses have explicit times,
   * or the platform's linear motion model has a motion reference other than the dwell's epoch
   * (the scenario computes the values from its platform keys at the generated pulse times,
   * with the dwell's epoch as the reference).
   */
  bool fd_doppler_written(const ConfigData& config, const DwellIdentity& identity) noexcept;

  /**
   * The SRP Doppler of each pulse of the dwell `identity`, s/s, as the scenario computes it
   * (scenario_detail::srp_doppler_value) at the platform's poses (fd_platform_poses): the
   * value the pipeline certifies. A pulse outside the knots, or on the scene reference point,
   * takes 0 (execute() refuses such a dwell before it runs). Throws std::bad_alloc.
   */
  std::vector<double> fd_doppler(const ConfigData& config, const DwellIdentity& identity);

  /**
   * The delay support the dwell declares: SarCollection::delay_support_s, or [0, 0] without
   * targets while the point mechanism is bound (points_bound: it requires a zero support of an
   * empty scene). A terrain scene without targets binds no point mechanism and keeps
   * SarCollection::delay_support_s.
   */
  std::array<double, 2> fd_delay_support(const ConfigData& config) noexcept;

  /**
   * The pipeline's certification of the dwell `identity`, run on the host before it runs, with
   * the header include/curf/simulation/sar/fd_sar_support.hpp on the poses the pipeline
   * uses (fd_platform_poses; the targets as the point scene places them): at each pulse the
   * declared Doppler (fd_doppler) against the geometry, and each target's differential delay
   * against the declared support (fd_delay_support), or a zero support without targets when
   * the point mechanism is bound (points_bound). The terrain clutter certifies nothing against
   * the support, so a terrain scene adds no check.
   * invalid_argument naming "sar.scene_reference_m" for a pulse whose phase center is on the
   * scene reference point (or too close to certify a distance), and the target
   * ("targets.targets[i]", "targets.plain[i]") for a target whose delay leaves the support or
   * that is on the phase center; internal when the host cannot certify (not strict IEEE
   * binary64) or the declared Doppler is not certified. Coverage is check_coverage's.
   */
  Status check_fd_geometry(const ConfigData& config,
                           const DwellIdentity& identity,
                           config::Error& error) noexcept;
  /// @}

  /**
   * The transmit phase centers of the monostatic platform of `config` at each transmit time of
   * the dwell `identity` outside the frequency domain: `times` (seconds after its epoch: the
   * history fills and the pulses, the staggered or explicit times, the FMCW ramp starts; with
   * jitter the nominal times, before the draw) and, per time, each transmit offset turned by
   * the platform's attitude and added to its position (with TDM-MIMO, Mode::fmcw with
   * Ramp::tx_sequence, only the offset of the antenna that transmits that ramp), the platform
   * posed on the host (knots by their cubic Hermite and slerp, a motion model by its law as
   * motion_pose computes it: a sampled base by its Hermite and slerp, a seakeeping model by its
   * base, the origin at rest without either). A time outside the platform's knots is left out.
   * Throws std::bad_alloc.
   */
  void transmit_centers(const ConfigData& config,
                        const DwellIdentity& identity,
                        std::vector<double>& times,
                        std::vector<std::vector<Vec3>>& centers);

  /**
   * The complex-scene mechanisms' tile checks of the dwell `identity`, on the host before it
   * runs, for each mesh with method po or sbr that is posed linearly or by a motion model: the
   * sphere around its tiles (MeshData's, posed at each transmit time) must lie farther than its
   * radius, with the mechanism's 1e-12 relative slack, from every transmit phase center (a radar
   * inside a mesh's reach), and in the frequency domain its differential delays must lie in the
   * declared support (fd_sar::validate_sphere). Every transmit time is checked in every mode: in
   * the frequency domain at the platform's pose (fd_platform_poses), otherwise at the transmit
   * phase centers transmit_centers gives (with jitter the nominal times, which the drawn times
   * can miss by up to the jitter bound). invalid_argument at "meshes[i]". The SBR paths' checks
   * and a mesh on a terrain object are the pipeline's.
   */
  Status check_mesh_geometry(const ConfigData& config,
                             const DwellIdentity& identity,
                             config::Error& error) noexcept;

  /**
   * How many scatterer-table device copies the complex scene has uploaded in this process
   * (complex_scene::scatterer_table_uploads), or 0 in a build without it. For the tests that
   * check setup() uploads a table once for every dwell after it.
   */
  std::uint64_t scatterer_table_uploads() noexcept;

  /**
   * Why the pipeline of `config` cannot run a second dwell through Session::rearm, nor its
   * first dwell again through Session::restage (a model or stage without ICollectionStart, or
   * a timeline that cannot restart), or null when it can. A pipeline that cannot is built anew
   * for every dwell's identity. The mode's reasons come first, then those of the scene content
   * (content_rearm_blocker).
   */
  const char* rearm_blocker(const ConfigData& config) noexcept;

  /**
   * Why a present scene content of `config` cannot run a second dwell (pipeline.cpp's table:
   * terrain, the sea, the wakes, and meshes unless every one is a scatterer table and there is
   * no mesh_scene), or null when every present one can.
   */
  const char* content_rearm_blocker(const ConfigData& config) noexcept;
  /// @}

  /**
   * Knot velocities of one target as the pipeline derives them when none are given: the
   * centered difference of the neighbors' positions (one-sided at the ends, zero for one
   * knot). False when a derived velocity is not finite; throws std::bad_alloc.
   */
  bool derive_velocities(std::span<const double> times_s,
                         std::span<const Vec3> positions,
                         std::vector<Vec3>& velocities);

  /**
   * The point scene's knot grid of `targets`: their times, or one knot at 0 s when there is
   * no target (the scene then needs no coverage).
   */
  std::vector<double> scene_times(const TargetsData& targets);

  /** The forward-scatter list of `targets`: (id, silhouette area) in target order. */
  std::vector<std::pair<std::int64_t, double>> forward_scatter(const TargetsData& targets);

  /** Run identity the library writes into the blocks and the run context. */
  inline constexpr std::uint64_t kRunId = 1, kScenarioId = 1, kSceneVersion = 1;

  /// @{
  /**
   * Names in the pipeline the scenario builders write and the typed path edits, re-arms and
   * reads: the models a re-arm updates (scene targets, waveform chips and parameters, platform
   * knots, the timeline's, antennas' and receiver gain's parameters; the bistatic pipeline
   * names them as the monostatic one does), the models the edits replace, and the stages whose
   * outputs a dwell gathers.
   */
  inline constexpr std::string_view kSceneModel = "scene", kWaveformModel = "waveform",
                                    kPlatformModel = "platform",
                                    kReceiverPlatformModel = "receiver_platform",
                                    kTimelineModel = "timeline",
                                    kTransmitAntennaModel = "tx_antenna",
                                    kReceiveAntennaModel = "rx_antenna",
                                    kGainModel = "receiver_gain",
                                    kPhaseErrorModel = "receiver_phase", kClutterModel = "clutter",
                                    kTerrainClutterModel = "terrain_clutter", kSeaModel = "sea",
                                    kReceiveStage = "receive", kSignalPort = "signal",
                                    kScheduleStage = "schedule", kPulsePort = "pulse";
  /// @}

  /** The pipeline of one dwell and the composer limits it needs. */
  struct PipelineBuild {
    ParamTree pipeline;
    std::size_t nodes = 0;   ///< values in the tree
    std::size_t models = 0;  ///< entries under `models`
  };

  /** Where a built pipeline holds the targets of its configuration. */
  enum class TargetsIn : std::uint8_t {
    /** Every target, with its knots, in the scene's trajectory in the tree. */
    tree,
    /**
     * In the trajectory form of the scene (plain_scene false) none in the tree: the scene is
     * configured with its capacities, the targets' knot epoch and one knot at 0 s (as without
     * targets), and takes the targets as arrays after prepare (Session::restage). The scenario
     * lists only the forward-scatter targets, whose IDs and silhouette areas configure the
     * RCS model; their rows are otherwise unused. The plain form keeps its targets in the tree.
     */
    arrays
  };

  /**
   * Whether a pipeline built with TargetsIn::arrays for `config` takes its targets after
   * prepare: the scene is in the trajectory form with at least one target.
   */
  bool targets_as_arrays(const ConfigData& config) noexcept;

  /**
   * Build the pipeline tree of dwell `identity` for `config`: the scenario tree, the scenario
   * parser and builders, then the typed path's edits (the scene's trajectory targets, the
   * sampled platform, timeline features and ID offset, execution section). `targets_in` says
   * where the targets go; with TargetsIn::arrays the tree is the same for every target list
   * with the same forward-scatter list. invalid_argument when the scenario rules refuse, with
   * the typed part (or "scenario $...") in `error`; out_of_memory or internal for other
   * failures. With `setup` (setup()'s build only, never execute()'s) the scenario's
   * plausibility checks run first: they log warnings and refuse a point target on the radar
   * for the whole collection.
   */
  Status build_pipeline(const ConfigData& config,
                        const DwellIdentity& identity,
                        PipelineBuild& out,
                        config::Error& error,
                        TargetsIn targets_in = TargetsIn::tree,
                        bool setup = false) noexcept;

  /// @{
  /**
   * The steps of build_pipeline, callable one at a time: the scenario-shaped tree of dwell
   * `identity` (what parse_scenario reads), the typed path's edits of the pipeline the scenario
   * builders wrote, and the conversion of a scenario Node to a ParamTree, which adds the number
   * of values to `count`. They throw on failure, as the scenario builders do.
   */
  ParamTree scenario_tree(const ConfigData& config,
                          const DwellIdentity& identity,
                          TargetsIn targets_in = TargetsIn::tree);
  void edit(const ConfigData& config,
            const DwellIdentity& identity,
            scenario_detail::Pipeline& pipeline,
            TargetsIn targets_in = TargetsIn::tree);
  ParamTree convert(const scenario_detail::Node& node, std::size_t& count);
  /// @}

  /**
   * The typed part that a pipeline path of a model's params names, for a refusal the composer
   * reports while it configures or prepares the pipeline of `config`:
   * "$.models.clutter.params<rest>" becomes "clutter<rest>" when `config` has land clutter. The
   * terrain and sea models name their key in `message` instead ("terrain clutter region must
   * ...", "sea clutter patch_spacing_m must ..."), so a path of theirs
   * ("$.models.terrain_clutter...", "$.models.terrain...", "$.models.ocean...", "$.models.sea...")
   * becomes the field the message names (terrain_field, sea_field); when the message names none
   * (a refusal of the composer's schema validation), the typed part ("terrain.clutter",
   * "terrain.surface", "sea.clutter", "sea.surface") followed by the rest of the path, since the
   * typed names are the model's keys. Absent when no present content owns `path` (the pipeline
   * path is then kept). Throws std::bad_alloc.
   */
  std::optional<std::string> typed_pipeline_path(std::string_view path,
                                                 const ConfigData& config,
                                                 std::string_view message = {});

  /** The run-context document: run identity, one clock and one phase reference at `origin`. */
  ParamTree run_context_tree(Epoch origin);

  /** Whether the receiver hardware effects (STC, filter, ADC) are built in. */
  bool receiver_hardware_available() noexcept;

  /// @{
  /**
   * Test access to one Simulator, compiled only into the test build of the library sources
   * (CURF_SIMULATOR_TEST_HOOKS); the shipped library has none of it. A Probe changes how
   * the next dwells run: `force_rebuild` builds a new pipeline for every dwell instead of
   * applying changes in place, `cannot_rearm` makes the prepared pipeline count as one that
   * cannot be re-armed, as rearm_blocker reports it for a configuration (the first dwell after
   * setup() runs the prepared pipeline, every later dwell a pipeline built for its identity),
   * `refuse_rearm` makes every in-place update (a re-arm or a restage) behave as one the
   * Session refused (the dwell is then rebuilt), `skip_coverage` leaves the knot coverage to
   * the pipeline (a query outside the knots then fails the dwell), `refuse_load` makes a
   * rebuild's target load name a scene model the pipeline does not have, so the Session
   * refuses it, `fail_block` makes the gather of that block index (counted within the dwell)
   * fail with internal, `throw_update` makes execute() throw a std::runtime_error before it
   * applies the dwell's changes, `record_ids` collects every transmission ID the dwell's
   * blocks list, and `during_dwell` is called with `context` on the executing thread once the
   * dwell's first block was pushed. DwellRecord describes the last dwell that ran. A probe
   * stays until it is replaced or setup() succeeds. TableStorage observes the field storage
   * of the antenna tables the Simulator holds (transmit H, transmit V, receive H, receive V;
   * empty for a pattern that is no table), applied and pending, without keeping it. The calls
   * take the object's call reservation and return false when another call is active or the
   * Simulator is empty (moved-from, unallocated).
   */
  struct Probe {
    bool force_rebuild = false;
    bool cannot_rearm = false;
    bool refuse_rearm = false;
    bool skip_coverage = false;
    bool refuse_load = false;
    std::int64_t fail_block = -1;
    bool throw_update = false;
    bool record_ids = false;
    void (*during_dwell)(void* context) = nullptr;
    void* context = nullptr;
  };
  enum class Route : std::uint8_t {
    prepared,  ///< the pipeline setup() prepared, as it was
    in_place,  ///< Session::rearm, or Session::restage of the pipeline setup() prepared
    rebuilt    ///< a new pipeline
  };
#if defined(CURF_SIMULATOR_TEST_HOOKS)
  /**
   * Wall times of one execute() in milliseconds (std::chrono::steady_clock), each step timed
   * once; a step that did not run stays 0. The rebuild steps are also filled by setup(), whose
   * record is then cleared.
   */
  struct DwellProfile {
    double execute_ms = 0;  ///< the whole call, from entry to the dwell's record
    double config_ms = 0;   ///< state and device checks, then current plus pending (next_config)
    double checks_ms = 0;   ///< combination, timing, identity, coverage and size checks
    double apply_ms = 0;    ///< apply(): the route, then the re-arm or the rebuild
    double rearm_ms = 0;    ///< in place: the re-arm (Session::rearm and its inputs)
    /// @{
    /** Rebuilt: the steps of the rebuild, in order. */
    double build_ms = 0;      ///< build_pipeline
    double session_ms = 0;    ///< composer options and the new Session object
    double view_ms = 0;       ///< ParamTree::view of the pipeline tree
    double configure_ms = 0;  ///< Session::configure
    double tables_ms = 0;     ///< the antenna tables loaded as arrays
    double release_ms = 0;    ///< the previous pipeline closed, drained and destroyed
    double context_ms = 0;    ///< the run-context tree and RunContextOwner::from_params
    double prepare_ms = 0;    ///< consumer streams, Session::prepare, the output endpoints
    double load_ms = 0;       ///< the targets loaded as arrays (Session::restage)
    /// @}
    double output_ms = 0;  ///< configuration kept, dwell buffer and pulse bookkeeping
    double dwell_ms = 0;   ///< run_dwell: every block pushed, gathered, then synchronized
  };
  struct DwellRecord {
    Route route = Route::prepared;
    std::string reason;  ///< why the dwell was rebuilt
    std::int64_t collection_id = 0, id_offset = 0;
    std::vector<std::int64_t> window_ids;        ///< nominal transmission ID of each pulse
    std::vector<std::int64_t> transmission_ids;  ///< with record_ids: every listed ID, sorted
    DwellProfile profile;                        ///< wall times of the dwell's execute()
  };
  struct TableStorage {
    using Field = std::weak_ptr<const std::vector<Complex>>;
    std::array<Field, 4> applied, pending;
    bool has_pending = false;  ///< an antenna update is pending
  };
  bool set_probe(Simulator& simulator, const Probe& probe) noexcept;
  bool dwell_record(const Simulator& simulator, DwellRecord& record) noexcept;
  bool table_storage(const Simulator& simulator, TableStorage& storage) noexcept;
#endif
  /// @}
}  // namespace curf::simulator_detail
