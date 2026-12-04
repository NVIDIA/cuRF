// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Where a curf::Simulator dwell spends its wall time, for one target count: the steps
 * of execute() for rebuilt, in-place and unchanged dwells, the steps of the pipeline build, and
 * the parts of Session::configure that can be timed from outside the runtime.
 *
 * Usage: curf_simulator_profile N [DWELLS]
 *
 * N targets (0 or more) of 16 knots with velocities, 512 pulses of 1024 samples, a Barker-13
 * phase code, thermal noise, scene.max_targets 1000 and scene.max_knots 16. Run one process per
 * N. After a warm-up, DWELLS dwells (default 20) of each kind are timed with
 * std::chrono::steady_clock, and every row prints the median, minimum and maximum in
 * milliseconds.
 *
 * - Dwells: execute() timed by the caller, and the dwell profile the test build of the library
 *   records (internal.hpp, DwellProfile). Rebuilds are forced with the test probe, and every
 *   rebuilt or in-place dwell gets new knots. Dwells with a new receiver gain only, against
 *   dwells with nothing pending; and, on a second Simulator with analytic Gaussian antennas
 *   (which read the beam), dwells with a new beam only against its dwells with nothing
 *   pending. Dwells with a new carrier only and with a new peak power only (the timeline's
 *   parameters, in place), and with a new PRF only, a new range gate start only and a new
 *   pulse count only (512 and 448 pulses, re-planned in place). The block shape of a pulse
 *   count applied in place: Simulators prepared at 64 pulses and run at 512, and prepared at
 *   512 and run at 64 and at 448 (blocks of the prepared shape), against Simulators set up at
 *   the count they run (their own shape) and against the same dwells rebuilt, all with nothing
 *   pending after the change. On a third Simulator with 1024 x 1024 table antennas (loaded from
 *   node counts), dwells with a new beam only against its dwells with nothing pending. On a
 *   fourth with a polynomial receiver phase error, dwells with nothing pending in place against
 *   the same dwells rebuilt (forced). On Simulators with capacity.max_chips 64, dwells with
 *   new chips of the same count (DwellChips), with a code of another length (13 and 20
 *   chips) and, with an LFM pulse, a new bandwidth, each against its dwells with nothing
 *   pending. On Simulators with an analytic Gaussian pattern, a four-element receive array and
 *   1024 x 1024 table antennas, dwells after an update_antenna() (always a rebuild: other
 *   beamwidths, another transmit offset, a table of other values), alternating, against each
 *   Simulator's dwells with nothing pending, and the update_antenna() call itself. What
 *   capacity.max_chips (0, 1e5, 1e6, 1e7) costs: setup()'s time and the device memory a
 *   Simulator holds after it.
 * - Pipeline build: the steps of build_pipeline called one at a time on the configuration of
 *   the first dwell with the targets in the tree, then build_pipeline itself, with the targets
 *   in the tree and as arrays (what a rebuild builds).
 * - Configure: ParamTree::view and config::copy_params of the whole pipeline tree, the scene
 *   model's schema normalization and construction through the Session's registry, and
 *   Session::configure of the N-target pipeline and of the same pipeline without targets.
 *
 * This is a measurement, not a test: it fails only when a call fails.
 */
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <curf/simulator/runtime/session.hpp>
#include <curf/simulator/simulator.hpp>
#include <functional>
#include <memory>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "internal.hpp"
#include "spec.hpp"
#include "support.hpp"

namespace {
  using namespace curf;
  namespace detail = curf::simulator_detail;
  using Vec3 = std::array<double, 3>;
  using Clock = std::chrono::steady_clock;

  constexpr std::int64_t kEpoch = 1400000000000000000;  // GPS ns of the first dwell
  constexpr std::int64_t kPulses = 512, kSamples = 1024;
  constexpr double kSampleRate = 10.0e6;  // Hz, one sample per chip
  constexpr int kKnots = 16;
  constexpr int kWarmUp = 3;  // untimed dwells and builds of each kind
  constexpr const char* kSceneType = "curf.simulation.scene.points";

  double ms_since(Clock::time_point& mark) {
    const Clock::time_point now = Clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - mark).count();
    mark = now;
    return ms;
  }

  void check(Status status, const Simulator& simulator, const char* call) {
    if (is_ok(status)) return;
    const config::Error& error = simulator.last_error();
    throw std::runtime_error(std::string(call) +
                             " failed: " + (status.message ? status.message : "") + " [" +
                             error.path + ": " + error.message + "]");
  }
  void check(Status status, const config::Error& error, const char* call) {
    if (is_ok(status)) return;
    throw std::runtime_error(std::string(call) +
                             " failed: " + (status.message ? status.message : "") + " [" +
                             error.path + ": " + error.message + "]");
  }

  std::vector<std::array<double, 2>> barker13() {
    std::vector<std::array<double, 2>> chips;
    for (const int sign : {1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1})
      chips.push_back({double(sign), 0.0});
    return chips;
  }

  sim::SimulatorConfig make_config(const std::vector<std::array<double, 2>>& chips) {
    sim::SimulatorConfig config;
    config.timing.prf_hz = 5000.0;
    config.timing.pulses = kPulses;
    config.timing.samples = kSamples;
    config.timing.sample_rate_hz = kSampleRate;
    config.timing.sample_delay_s = 10.0e-6;  // the window covers about 1.5 to 16.8 km
    config.waveform.carrier_hz = 9.5e9;
    config.waveform.peak_power_w = 1.0e3;
    config.waveform.family = sim::WaveformFamily::phase_code;
    config.waveform.chip_duration_s = 1.0 / kSampleRate;
    config.waveform.chips = chips;
    config.antenna.transmit.power_gain = config.antenna.receive.power_gain = 1000.0;
    config.receiver.noise = sim::Noise{};  // thermal k T F B, 290 K, F = 1
    config.receiver.gain = 1.0;
    config.scene.max_targets = 1000;
    config.scene.max_knots = 16;
    config.epoch = Epoch{kEpoch};
    return config;
  }

  // N targets on straight lines through the receive window: target i starts at range
  // 2.5 km + 12 km (i + 0.5) / N, spread in azimuth, moving radially at -50 to 50 m/s.
  struct Targets {
    int count = 0;
    std::vector<double> times;
    std::vector<std::vector<Vec3>> positions, velocities;
    std::vector<sim::TargetTrajectory> list;

    explicit Targets(int n)
        : count(n),
          times(kKnots),
          positions(n, std::vector<Vec3>(kKnots)),
          velocities(n, std::vector<Vec3>(kKnots)),
          list(n) {}

    // Knots at kKnots instants from `from_s` to `to_s` after `start`.
    sim::TargetUpdate knots(Epoch start, double from_s, double to_s) {
      const double t0 = static_cast<double>(start.gps_ns - kEpoch) * 1e-9;
      for (int k = 0; k < kKnots; ++k) times[k] = from_s + (to_s - from_s) * k / (kKnots - 1);
      for (int i = 0; i < count; ++i) {
        const double fraction = (i + 0.5) / count;
        const double range = 2500.0 + 12000.0 * fraction;
        const double azimuth = (fraction - 0.5) * std::numbers::pi / 3;
        const Vec3 u{std::cos(azimuth), std::sin(azimuth), 0.0};
        const double speed = -50.0 + 100.0 * fraction;
        for (int k = 0; k < kKnots; ++k) {
          const double t = t0 + times[k];
          for (int d = 0; d < 3; ++d) {
            positions[i][k][d] = (range + speed * t) * u[d];
            velocities[i][k][d] = speed * u[d];
          }
        }
        list[i] = sim::TargetTrajectory{};
        list[i].id = i + 1;
        list[i].rcs_sqm = 10.0;
        list[i].position_m = positions[i];
        list[i].velocity_m_s = velocities[i];
      }
      return {{start, times}, list};
    }
  };

  // The samples of one table row.
  struct Row {
    std::string label;
    std::vector<double> values;
  };

  class Table {
   public:
    explicit Table(std::string title) : title_(std::move(title)) {}
    // The row `label`, created on first use.
    std::vector<double>& operator[](const std::string& label) {
      for (Row& row : rows_)
        if (row.label == label) return row.values;
      rows_.push_back({label, {}});
      return rows_.back().values;
    }
    void print() const {
      std::printf("\n%s\n", title_.c_str());
      std::printf("  %-58s %10s %10s %10s\n", "span (ms)", "median", "min", "max");
      for (const Row& row : rows_) {
        std::vector<double> v = row.values;
        if (v.empty()) continue;
        std::sort(v.begin(), v.end());
        const std::size_t n = v.size();
        const double median = n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
        std::printf("  %-58s %10.3f %10.3f %10.3f\n",
                    row.label.c_str(),
                    median,
                    v.front(),
                    v.back());
      }
    }

   private:
    std::string title_;
    std::vector<Row> rows_;
  };

  detail::DwellRecord record_of(const Simulator& simulator) {
    detail::DwellRecord record;
    if (!detail::dwell_record(simulator, record)) throw std::runtime_error("dwell_record failed");
    return record;
  }

  void require_route(const detail::DwellRecord& record, detail::Route route, const char* what) {
    if (record.route != route) throw std::runtime_error(std::string(what) + ": unexpected route");
  }

  // One timed execute() and its record's profile, added to `table` (rows in execute order).
  void add_dwell(Table& table, double outer_ms, const detail::DwellProfile& p, bool rebuilt) {
    table["execute(), timed by the caller"].push_back(outer_ms);
    table["execute(), timed inside (DwellProfile::execute_ms)"].push_back(p.execute_ms);
    table["  state checks, next_config (copy of current + pending)"].push_back(p.config_ms);
    table["  checks: combination, timing, identity, coverage, size"].push_back(p.checks_ms);
    table["  apply(): route + re-arm or rebuild"].push_back(p.apply_ms);
    if (rebuilt) {
      const double steps = p.build_ms + p.session_ms + p.view_ms + p.configure_ms + p.tables_ms +
                           p.release_ms + p.context_ms + p.prepare_ms + p.load_ms;
      table["    build_pipeline"].push_back(p.build_ms);
      table["    ComposerOptions + Session object"].push_back(p.session_ms);
      table["    ParamTree::view of the pipeline tree"].push_back(p.view_ms);
      table["    Session::configure"].push_back(p.configure_ms);
      table["    antenna tables loaded as arrays"].push_back(p.tables_ms);
      table["    release of the old pipeline [syncs]"].push_back(p.release_ms);
      table["    RunContextOwner::from_params (+ its tree)"].push_back(p.context_ms);
      table["    prepare + consumer streams + endpoints [syncs]"].push_back(p.prepare_ms);
      table["    targets loaded as arrays (Session::restage) [syncs]"].push_back(p.load_ms);
      table["    rest of apply: classify, free the pipeline tree"].push_back(p.apply_ms - steps);
    } else {
      table["    Session::rearm and its inputs"].push_back(p.rearm_ms);
    }
    table["  keep config, dwell buffer, pulse bookkeeping"].push_back(p.output_ms);
    table["  run_dwell: push/step/pull/gather, then sync [syncs]"].push_back(p.dwell_ms);
    const double parts = p.config_ms + p.checks_ms + p.apply_ms + p.output_ms + p.dwell_ms;
    table["sum of the five parts above"].push_back(parts);
    table["caller's total minus the sum (outside the parts)"].push_back(outer_ms - parts);
  }

  ComposerOptions options_for(const detail::PipelineBuild& build) {
    ComposerOptions options;
    options.builtins = simtest::builtins;
    options.config.max_nodes =
        std::max<std::size_t>(options.config.max_nodes, 2 * build.nodes + 1024);
    options.maximum_models = std::max<std::size_t>(options.maximum_models, build.models + 16);
    return options;
  }

  detail::PipelineBuild build_of(const detail::ConfigData& config,
                                 const detail::DwellIdentity& identity,
                                 detail::TargetsIn targets_in = detail::TargetsIn::tree) {
    detail::PipelineBuild build;
    config::Error error{};
    check(detail::build_pipeline(config, identity, build, error, targets_in),
          error,
          "build_pipeline");
    return build;
  }

  // The steps of build_pipeline, one at a time (the same calls in the same order), then the
  // call itself.
  void profile_build(Table& table,
                     const detail::ConfigData& config,
                     const detail::DwellIdentity& identity,
                     bool timed) {
    auto steps = [&](const char* label, double ms) {
      if (timed) table[label].push_back(ms);
    };
    Clock::time_point mark = Clock::now();
    const Clock::time_point start = mark;
    std::optional<ParamTree> tree(detail::scenario_tree(config, identity));
    steps("scenario_tree (typed values -> scenario ParamTree)", ms_since(mark));
    const Params view = tree->view();
    steps("ParamTree::view of the scenario tree", ms_since(mark));
    const scenario_detail::RunIdentity run{detail::kRunId,
                                           detail::kScenarioId,
                                           detail::kSceneVersion};
    std::optional<scenario_detail::Scenario> parsed(scenario_detail::parse_scenario(view, run));
    steps("parse_scenario", ms_since(mark));
    std::optional<scenario_detail::Pipeline> pipeline(std::in_place);
    scenario_detail::add_scene(*parsed, *pipeline);
    steps("add_scene", ms_since(mark));
    scenario_detail::add_platform(*parsed, *pipeline);
    steps("add_platform", ms_since(mark));
    scenario_detail::add_radar(*parsed, *pipeline);
    steps("add_radar", ms_since(mark));
    scenario_detail::add_simulation(*parsed, *pipeline);
    steps("add_simulation", ms_since(mark));
    scenario_detail::add_execution(*parsed, {}, *pipeline);
    steps("add_execution", ms_since(mark));
    detail::edit(config, identity, *pipeline);
    steps("edit (typed edits: scene trajectory targets, ...)", ms_since(mark));
    std::optional<scenario_detail::Node> document(pipeline->document());
    steps("Pipeline::document (deep copy of the models)", ms_since(mark));
    std::size_t nodes = 0;
    std::optional<ParamTree> converted(detail::convert(*document, nodes));
    steps("convert (Node -> ParamTree)", ms_since(mark));
    document.reset();
    pipeline.reset();
    parsed.reset();
    tree.reset();
    steps("free the scenario tree, Scenario, Pipeline, document", ms_since(mark));
    converted.reset();
    steps("free the converted pipeline tree", ms_since(mark));
    steps("sum of the steps above",
          std::chrono::duration<double, std::milli>(mark - start).count());

    mark = Clock::now();
    std::optional<detail::PipelineBuild> build(build_of(config, identity));
    steps("build_pipeline called whole", ms_since(mark));
    build.reset();
    steps("free its pipeline tree", ms_since(mark));
    build.emplace(build_of(config, identity, detail::TargetsIn::arrays));
    steps("build_pipeline called whole, targets as arrays", ms_since(mark));
    build.reset();
    steps("free its pipeline tree (targets as arrays)", ms_since(mark));
    if (timed) table["values in the pipeline tree (count, not ms)"].push_back(double(nodes));
  }

  // The parts of Session::configure timed from outside, on the pipeline of `config`, and
  // Session::configure of the pipeline of `empty` (the same without targets).
  void profile_configure(Table& table,
                         const detail::ConfigData& config,
                         const detail::ConfigData& empty,
                         const detail::DwellIdentity& identity,
                         bool timed) {
    auto step = [&](const char* label, double ms) {
      if (timed) table[label].push_back(ms);
    };
    detail::PipelineBuild build = build_of(config, identity);
    const ComposerOptions options = options_for(build);
    config::Error error{};

    Clock::time_point mark = Clock::now();
    const Params view = build.pipeline.view();
    step("ParamTree::view of the pipeline tree", ms_since(mark));
    config::Document* copy = nullptr;
    check(config::copy_params(view, copy, error, options.config), error, "copy_params");
    step("config::copy_params of the pipeline tree", ms_since(mark));
    config::destroy_document(copy);
    step("destroy that copy", ms_since(mark));

    auto session = std::make_unique<Session>(options);
    step("ComposerOptions + Session object", ms_since(mark));
    check(session->configure(view, error), error, "Session::configure");
    step("Session::configure, N targets", ms_since(mark));

    RegisteredType scene{};
    check(session->registry().find(kSceneType, scene), error, "Registry::find");
    const ParamTree* scene_params = build.pipeline.find("models");
    if (scene_params) scene_params = scene_params->find("scene");
    if (scene_params) scene_params = scene_params->find("params");
    if (!scene_params) throw std::runtime_error("the pipeline has no models.scene.params");
    mark = Clock::now();
    const Params scene_view = scene_params->view();
    step("ParamTree::view of models.scene.params", ms_since(mark));
    config::Document* normalized = nullptr;
    check(config::normalize_params(*scene.schema, scene_view, normalized, error, options.config),
          error,
          "normalize_params");
    step("config::normalize_params of the scene params (schema)", ms_since(mark));
    ModelObject object;
    check(session->registry().create_model(kSceneType, config::params(*normalized), object),
          error,
          "create_model");
    step("scene model construction (Registry::create_model)", ms_since(mark));
    destroy_model(object);
    config::destroy_document(normalized);
    step("destroy that scene model and its params", ms_since(mark));
    session.reset();
    step("destroy the configured, unprepared Session", ms_since(mark));

    detail::PipelineBuild bare = build_of(empty, identity);
    const ComposerOptions bare_options = options_for(bare);
    const Params bare_view = bare.pipeline.view();
    auto bare_session = std::make_unique<Session>(bare_options);
    mark = Clock::now();
    check(bare_session->configure(bare_view, error), error, "Session::configure (0 targets)");
    const double bare_ms = ms_since(mark);
    step("Session::configure, the same pipeline with 0 targets", bare_ms);
    bare_session.reset();
    if (timed) {
      const double with_ms = table["Session::configure, N targets"].back();
      table["  difference: target-dependent part"].push_back(with_ms - bare_ms);
    }
  }

  // update_antenna (always a rebuild), on Simulators with the antennas below: dwells with
  // nothing pending, then dwells after an update_antenna that alternates between two antennas
  // (an analytic pattern's beamwidths; a four-element array's transmit offset; two 1024 x 1024
  // tables of other values), and the update_antenna() call itself; into `antenna_tables`.
  void profile_antennas(int n,
                        int dwells,
                        const sim::SimulatorConfig& config,
                        const sim::SimulatorConfig& tabled,
                        const std::vector<std::array<double, 2>>& field_h,
                        std::vector<Table>& antenna_tables) {
    antenna_tables.reserve(9);  // the profile below holds references into it
    double outer = 0;
    const auto profile_antenna = [&](const sim::SimulatorConfig& base_config,
                                     const std::array<sim::Antenna, 2>& alternate,
                                     const std::string& what) {
      Simulator a;
      check(a.setup(base_config), a, "setup (antenna)");
      sim::NextDwell next_a;
      check(a.next_dwell(next_a), a, "next_dwell");
      Targets a_targets(n);
      check(a.update_targets(a_targets.knots(
                next_a.start,
                next_a.first_query_s,
                (2 * dwells + 2 * kWarmUp + 2) * next_a.duration_s + next_a.last_query_s)),
            a,
            "update_targets (antenna)");
      const auto a_dwell = [&](double& outer_ms) {
        Clock::time_point mark = Clock::now();
        check(a.execute(), a, "execute (antenna)");
        outer_ms = ms_since(mark);
        return record_of(a);
      };
      for (int d = 0; d < kWarmUp; ++d) a_dwell(outer);
      Table& still = antenna_tables.emplace_back(what + ", dwell with nothing pending: execute()");
      for (int d = 0; d < dwells; ++d) {
        const detail::DwellRecord record = a_dwell(outer);
        require_route(record, detail::Route::in_place, "nothing pending (antenna)");
        add_dwell(still, outer, record.profile, false);
      }
      for (int d = 0; d < kWarmUp; ++d) {
        check(a.update_antenna(alternate[static_cast<std::size_t>(d % 2)]), a, "antenna");
        a_dwell(outer);
      }
      Table& changed =
          antenna_tables.emplace_back(what + ", dwell after update_antenna: execute()");
      Table& call = antenna_tables.emplace_back(what + ": update_antenna(), timed by the caller");
      for (int d = 0; d < dwells; ++d) {
        Clock::time_point mark = Clock::now();
        check(a.update_antenna(alternate[static_cast<std::size_t>((d + kWarmUp) % 2)]),
              a,
              "update_antenna");
        call["update_antenna()"].push_back(ms_since(mark));
        const detail::DwellRecord record = a_dwell(outer);
        require_route(record, detail::Route::rebuilt, "an antenna update");
        add_dwell(changed, outer, record.profile, true);
      }
    };
    {
      sim::SimulatorConfig analytic = config;
      analytic.antenna.transmit = {.type = sim::AntennaType::analytic,
                                   .family = sim::PatternFamily::gaussian,
                                   .az_beamwidth_rad = 1.0,
                                   .el_beamwidth_rad = 1.0,
                                   .power_gain = 1000.0};
      analytic.antenna.receive = analytic.antenna.transmit;
      sim::Antenna wider = analytic.antenna;
      wider.transmit.az_beamwidth_rad = wider.receive.az_beamwidth_rad = 1.1;
      profile_antenna(analytic, {wider, analytic.antenna}, "An analytic pattern's beamwidth");
      static const std::vector<Vec3> kFour{{0.0, -0.0225, 0.0},
                                           {0.0, -0.0075, 0.0},
                                           {0.0, 0.0075, 0.0},
                                           {0.0, 0.0225, 0.0}};
      sim::SimulatorConfig array = config;
      array.antenna.array = sim::ReceiveArray{kFour, Vec3{0.1, 0.0, 0.0}};
      sim::Antenna moved = array.antenna;
      moved.array = sim::ReceiveArray{kFour, Vec3{0.0, 0.05, 0.0}};
      profile_antenna(array, {moved, array.antenna}, "A four-element array's transmit offset");
      std::vector<std::array<double, 2>> other_h(field_h.size());
      for (std::size_t i = 0; i < field_h.size(); ++i) other_h[i] = {0.9 * field_h[i][0], 0.0};
      sim::Antenna other_table = tabled.antenna;
      other_table.transmit.table.field_h = other_h;
      other_table.receive.table.field_h = other_h;
      profile_antenna(tabled, {other_table, tabled.antenna}, "1024 x 1024 tables of other values");
    }
  }

  int run(int n, int dwells) {
    const std::vector<std::array<double, 2>> chips = barker13();
    const sim::SimulatorConfig config = make_config(chips);
    Targets targets(n);
    Simulator simulator;
    check(simulator.setup(config), simulator, "setup");

    sim::NextDwell next;
    check(simulator.next_dwell(next), simulator, "next_dwell");
    const sim::NextDwell first = next;
    sim::TargetUpdate update = targets.knots(next.start, next.first_query_s, next.last_query_s);
    check(simulator.update_targets(update), simulator, "update_targets");
    check(simulator.execute(), simulator, "execute (first dwell)");

    // One dwell with new knots, timed by the caller.
    auto dwell = [&](bool new_knots, double& outer_ms) {
      check(simulator.next_dwell(next), simulator, "next_dwell");
      if (new_knots) {
        update = targets.knots(next.start, next.first_query_s, next.last_query_s);
        check(simulator.update_targets(update), simulator, "update_targets");
      }
      Clock::time_point mark = Clock::now();
      check(simulator.execute(), simulator, "execute");
      outer_ms = ms_since(mark);
      return record_of(simulator);
    };
    double outer = 0;
    for (int d = 0; d < kWarmUp; ++d) dwell(true, outer);
    detail::Probe force;
    force.force_rebuild = true;
    if (!detail::set_probe(simulator, force)) throw std::runtime_error("set_probe failed");
    for (int d = 0; d < kWarmUp; ++d) dwell(true, outer);
    if (!detail::set_probe(simulator, {})) throw std::runtime_error("set_probe failed");
    dwell(true, outer);

    Table in_place("In-place dwell (new knots every dwell): execute()");
    for (int d = 0; d < dwells; ++d) {
      const detail::DwellRecord record = dwell(true, outer);
      require_route(record, detail::Route::in_place, "in place");
      add_dwell(in_place, outer, record.profile, false);
    }

    // Knots that cover the next dwells, then dwells with nothing pending.
    check(simulator.next_dwell(next), simulator, "next_dwell");
    update = targets.knots(next.start,
                           next.first_query_s,
                           (7 * dwells + 2) * next.duration_s + next.last_query_s);
    check(simulator.update_targets(update), simulator, "update_targets");
    check(simulator.execute(), simulator, "execute");
    Table unchanged("Dwell with nothing pending: execute() (a re-arm with no new data)");
    for (int d = 0; d < dwells; ++d) {
      const detail::DwellRecord record = dwell(false, outer);
      require_route(record, detail::Route::in_place, "nothing pending");
      add_dwell(unchanged, outer, record.profile, false);
    }
    // A new carrier, then a new peak power, before every dwell (alternating), nothing else.
    Table carrier("Dwell with a new carrier only: execute() (a re-arm with the timeline)");
    sim::Waveform waveform = config.waveform;
    for (int d = 0; d < dwells; ++d) {
      waveform.carrier_hz = d % 2 == 0 ? 9.6e9 : 9.5e9;
      check(simulator.update_waveform(waveform), simulator, "update_waveform (carrier)");
      const detail::DwellRecord record = dwell(false, outer);
      require_route(record, detail::Route::in_place, "a carrier");
      add_dwell(carrier, outer, record.profile, false);
    }
    Table power("Dwell with a new peak power only: execute() (a re-arm with the timeline)");
    for (int d = 0; d < dwells; ++d) {
      waveform.peak_power_w = d % 2 == 0 ? 2.0e3 : 1.0e3;
      check(simulator.update_waveform(waveform), simulator, "update_waveform (power)");
      const detail::DwellRecord record = dwell(false, outer);
      require_route(record, detail::Route::in_place, "a peak power");
      add_dwell(power, outer, record.profile, false);
    }
    // A new receiver gain before every dwell (alternating 1.5 and 1.0), nothing else.
    Table gain("Dwell with a new receiver gain only: execute() (a re-arm with the gain)");
    sim::Receiver receiver = config.receiver;
    for (int d = 0; d < dwells; ++d) {
      receiver.gain = d % 2 == 0 ? 1.5 : 1.0;
      check(simulator.update_receiver(receiver), simulator, "update_receiver");
      const detail::DwellRecord record = dwell(false, outer);
      require_route(record, detail::Route::in_place, "a gain");
      add_dwell(gain, outer, record.profile, false);
    }

    // Timing changes before every dwell (alternating), nothing else: a PRF (5 and 5.1 kHz), a
    // range gate start (10 and 11 us), a pulse count (512 and 448, within max_pulses 512).
    Table prf("Dwell with a new PRF only: execute() (a re-arm with the timeline)");
    sim::Timing timing = config.timing;
    for (int d = 0; d < dwells; ++d) {
      timing.prf_hz = d % 2 == 0 ? 5100.0 : 5000.0;
      check(simulator.update_timing(timing), simulator, "update_timing (PRF)");
      const detail::DwellRecord record = dwell(false, outer);
      require_route(record, detail::Route::in_place, "a PRF");
      add_dwell(prf, outer, record.profile, false);
    }
    Table gate("Dwell with a new range gate start only: execute() (a re-arm with the timeline)");
    for (int d = 0; d < dwells; ++d) {
      timing.sample_delay_s = d % 2 == 0 ? 11.0e-6 : 10.0e-6;
      check(simulator.update_timing(timing), simulator, "update_timing (range gate)");
      const detail::DwellRecord record = dwell(false, outer);
      require_route(record, detail::Route::in_place, "a range gate");
      add_dwell(gate, outer, record.profile, false);
    }
    Table count("Dwell with a new pulse count only (448, 512): execute() (a re-arm, re-planned)");
    for (int d = 0; d < dwells; ++d) {
      timing.pulses = d % 2 == 0 ? 448 : kPulses;
      check(simulator.update_timing(timing), simulator, "update_timing (pulse count)");
      const detail::DwellRecord record = dwell(false, outer);
      require_route(record, detail::Route::in_place, "a pulse count");
      add_dwell(count, outer, record.profile, false);
    }

    // The block shape of a pulse count applied in place: a Simulator prepared at `prepared`
    // pulses runs `pulses` pulses as blocks of its prepared shape. Dwells with nothing pending
    // after the change, in place, against a Simulator set up at `pulses` (its own shape), and
    // the same dwells rebuilt (forced).
    std::vector<Table> shapes;
    const auto shape_rows = [&](std::int64_t prepared, std::int64_t pulses) {
      const auto measured = [&](std::int64_t setup_pulses, bool rebuild, const std::string& title) {
        sim::SimulatorConfig shaped = config;
        shaped.timing.pulses = setup_pulses;
        shaped.capacity.max_pulses = kPulses;
        Simulator shape;
        check(shape.setup(shaped), shape, "setup (block shape)");
        sim::NextDwell next_shape;
        check(shape.next_dwell(next_shape), shape, "next_dwell");
        Targets shape_targets(n);
        const double span_s = (dwells + kWarmUp + 3) * static_cast<double>(kPulses) / 5000.0;
        check(shape.update_targets(shape_targets.knots(next_shape.start,
                                                       next_shape.first_query_s,
                                                       span_s + next_shape.last_query_s)),
              shape,
              "update_targets (block shape)");
        check(shape.execute(), shape, "execute (block shape, first)");
        sim::Timing changed = shaped.timing;
        changed.pulses = pulses;
        check(shape.update_timing(changed), shape, "update_timing (block shape)");
        check(shape.execute(), shape, "execute (block shape, the change)");
        if (setup_pulses != pulses)
          require_route(record_of(shape), detail::Route::in_place, "the count change");
        if (rebuild && !detail::set_probe(shape, force))
          throw std::runtime_error("set_probe failed");
        const auto timed = [&](double& outer_ms) {
          Clock::time_point mark = Clock::now();
          check(shape.execute(), shape, "execute (block shape)");
          outer_ms = ms_since(mark);
          return record_of(shape);
        };
        for (int d = 0; d < kWarmUp; ++d) timed(outer);
        Table table(title);
        for (int d = 0; d < dwells; ++d) {
          const detail::DwellRecord record = timed(outer);
          require_route(record,
                        rebuild ? detail::Route::rebuilt : detail::Route::in_place,
                        "block shape");
          add_dwell(table, outer, record.profile, rebuild);
        }
        shapes.push_back(std::move(table));
      };
      const std::string what = std::to_string(pulses) + " pulses";
      measured(prepared,
               false,
               what + ", prepared at " + std::to_string(prepared) +
                   " (its blocks), nothing pending: execute()");
      measured(pulses, false, what + ", set up at " + what + ", nothing pending: execute()");
      measured(prepared,
               true,
               what + ", prepared at " + std::to_string(prepared) +
                   ", rebuilt (forced) every dwell: execute()");
    };
    shape_rows(64, kPulses);
    shape_rows(kPulses, 64);
    shape_rows(kPulses, 448);

    // The same configuration with analytic Gaussian antennas (1.2 rad beams, which cover the
    // targets), which read the beam: dwells with nothing pending, then a new beam before every
    // dwell (alternating between two directions, one in elevation, which tilts the patterns).
    sim::SimulatorConfig analytic = config;
    analytic.antenna.transmit = {.type = sim::AntennaType::analytic,
                                 .family = sim::PatternFamily::gaussian,
                                 .az_beamwidth_rad = 1.2,
                                 .el_beamwidth_rad = 1.2,
                                 .power_gain = 1000.0};
    analytic.antenna.receive = analytic.antenna.transmit;
    Simulator steered;
    check(steered.setup(analytic), steered, "setup (analytic antennas)");
    sim::NextDwell next_steered;
    check(steered.next_dwell(next_steered), steered, "next_dwell");
    Targets steered_targets(n);
    check(
        steered.update_targets(steered_targets.knots(
            next_steered.start,
            next_steered.first_query_s,
            (2 * dwells + 2 * kWarmUp + 2) * next_steered.duration_s + next_steered.last_query_s)),
        steered,
        "update_targets (analytic antennas)");
    const auto steered_dwell = [&](double& outer_ms) {
      Clock::time_point mark = Clock::now();
      check(steered.execute(), steered, "execute (analytic antennas)");
      outer_ms = ms_since(mark);
      return record_of(steered);
    };
    for (int d = 0; d < kWarmUp; ++d) steered_dwell(outer);
    Table steered_unchanged("Analytic antennas, dwell with nothing pending: execute()");
    for (int d = 0; d < dwells; ++d) {
      const detail::DwellRecord record = steered_dwell(outer);
      require_route(record, detail::Route::in_place, "nothing pending (analytic antennas)");
      add_dwell(steered_unchanged, outer, record.profile, false);
    }
    Table beam("Analytic antennas, dwell with a new beam only: execute() (a re-arm with it)");
    for (int d = 0; d < dwells; ++d) {
      check(steered.update_beam(d % 2 == 0 ? sim::Beam{0.05, 0.02} : sim::Beam{-0.03, 0.0}),
            steered,
            "update_beam");
      const detail::DwellRecord record = steered_dwell(outer);
      require_route(record, detail::Route::in_place, "a beam");
      add_dwell(beam, outer, record.profile, false);
    }

    // Table antennas of 1024 x 1024 nodes (loaded from node counts): dwells with nothing
    // pending, then a new beam before every dwell.
    constexpr std::size_t kTableNodes = 1024;
    std::vector<double> table_azimuth(kTableNodes), table_elevation(kTableNodes);
    for (std::size_t i = 0; i < kTableNodes; ++i) {
      table_azimuth[i] = -2.0 + 4.0 * static_cast<double>(i) / (kTableNodes - 1);
      table_elevation[i] = -1.2 + 2.4 * static_cast<double>(i) / (kTableNodes - 1);
    }
    std::vector<std::array<double, 2>> field_h(kTableNodes * kTableNodes),
        field_v(kTableNodes * kTableNodes, {0.0, 0.0});
    for (std::size_t r = 0; r < kTableNodes; ++r)
      for (std::size_t c = 0; c < kTableNodes; ++c) {
        const double a = table_azimuth[c], e = table_elevation[r];
        field_h[r * kTableNodes + c] = {30.0 * std::exp(-(a * a + e * e)), 0.0};
      }
    sim::SimulatorConfig tabled = config;
    tabled.antenna.transmit = {.type = sim::AntennaType::table, .power_gain = 1.0};
    tabled.antenna.transmit.table = {.reference_frequency_hz = 9.5e9,
                                     .azimuth_rad = table_azimuth,
                                     .elevation_rad = table_elevation,
                                     .field_h = field_h,
                                     .field_v = field_v};
    tabled.antenna.receive = tabled.antenna.transmit;
    tabled.antenna.nominal_rx_jones = std::array<std::array<double, 2>, 2>{{{1, 0}, {0, 0}}};
    Simulator table_steered;
    check(table_steered.setup(tabled), table_steered, "setup (table antennas)");
    sim::NextDwell next_table;
    check(table_steered.next_dwell(next_table), table_steered, "next_dwell");
    Targets table_targets(n);
    check(table_steered.update_targets(table_targets.knots(
              next_table.start,
              next_table.first_query_s,
              (2 * dwells + 2 * kWarmUp + 2) * next_table.duration_s + next_table.last_query_s)),
          table_steered,
          "update_targets (table antennas)");
    const auto table_dwell = [&](double& outer_ms) {
      Clock::time_point mark = Clock::now();
      check(table_steered.execute(), table_steered, "execute (table antennas)");
      outer_ms = ms_since(mark);
      return record_of(table_steered);
    };
    for (int d = 0; d < kWarmUp; ++d) table_dwell(outer);
    Table table_unchanged("1024 x 1024 table antennas, dwell with nothing pending: execute()");
    for (int d = 0; d < dwells; ++d) {
      const detail::DwellRecord record = table_dwell(outer);
      require_route(record, detail::Route::in_place, "nothing pending (table antennas)");
      add_dwell(table_unchanged, outer, record.profile, false);
    }
    Table table_beam("1024 x 1024 table antennas, dwell with a new beam only: execute()");
    for (int d = 0; d < dwells; ++d) {
      check(table_steered.update_beam(d % 2 == 0 ? sim::Beam{0.05, 0.02} : sim::Beam{-0.03, 0.0}),
            table_steered,
            "update_beam (table antennas)");
      const detail::DwellRecord record = table_dwell(outer);
      require_route(record, detail::Route::in_place, "a beam (table antennas)");
      add_dwell(table_beam, outer, record.profile, false);
    }

    // A receiver phase error (polynomial): dwells with nothing pending, in place, then the
    // same dwells rebuilt (forced), as every phase-error dwell used to be.
    sim::SimulatorConfig phased = config;
    phased.receiver.phase_error = sim::PhaseError{.quadratic_rad = 0.4, .cubic_rad = -0.3};
    Simulator phase;
    check(phase.setup(phased), phase, "setup (phase error)");
    sim::NextDwell next_phase;
    check(phase.next_dwell(next_phase), phase, "next_dwell");
    Targets phase_targets(n);
    check(phase.update_targets(phase_targets.knots(
              next_phase.start,
              next_phase.first_query_s,
              (2 * dwells + 3 * kWarmUp + 2) * next_phase.duration_s + next_phase.last_query_s)),
          phase,
          "update_targets (phase error)");
    const auto phase_dwell = [&](double& outer_ms) {
      Clock::time_point mark = Clock::now();
      check(phase.execute(), phase, "execute (phase error)");
      outer_ms = ms_since(mark);
      return record_of(phase);
    };
    for (int d = 0; d < kWarmUp; ++d) phase_dwell(outer);
    Table phase_in_place("Phase error, dwell with nothing pending (in place): execute()");
    for (int d = 0; d < dwells; ++d) {
      const detail::DwellRecord record = phase_dwell(outer);
      require_route(record, detail::Route::in_place, "nothing pending (phase error)");
      add_dwell(phase_in_place, outer, record.profile, false);
    }
    if (!detail::set_probe(phase, force)) throw std::runtime_error("set_probe failed");
    for (int d = 0; d < kWarmUp; ++d) phase_dwell(outer);
    Table phase_rebuilt("Phase error, dwell with nothing pending (forced rebuild): execute()");
    for (int d = 0; d < dwells; ++d) {
      const detail::DwellRecord record = phase_dwell(outer);
      require_route(record, detail::Route::rebuilt, "rebuilt (phase error)");
      add_dwell(phase_rebuilt, outer, record.profile, true);
    }

    // Waveform changes on their own Simulators (capacity.max_chips 64): dwells with nothing
    // pending, then dwells with a change before each (alternating): new chips of the same count
    // (Barker-13 and P4-13, DwellChips), a code of another length (13 and 20 chips, the
    // waveform's parameters), and, with an LFM pulse of the same length, a new bandwidth.
    std::vector<Table> waveform_tables;
    waveform_tables.reserve(6);  // the profile below holds references into it
    const auto profile_waveform = [&](const sim::SimulatorConfig& base_config,
                                      const std::array<sim::Waveform, 2>& alternate,
                                      const std::string& what) {
      Simulator w;
      check(w.setup(base_config), w, "setup (waveform)");
      sim::NextDwell next_w;
      check(w.next_dwell(next_w), w, "next_dwell");
      Targets w_targets(n);
      check(w.update_targets(w_targets.knots(
                next_w.start,
                next_w.first_query_s,
                (2 * dwells + 2 * kWarmUp + 2) * next_w.duration_s + next_w.last_query_s)),
            w,
            "update_targets (waveform)");
      const auto w_dwell = [&](double& outer_ms) {
        Clock::time_point mark = Clock::now();
        check(w.execute(), w, "execute (waveform)");
        outer_ms = ms_since(mark);
        return record_of(w);
      };
      for (int d = 0; d < kWarmUp; ++d) w_dwell(outer);
      Table& still = waveform_tables.emplace_back(what + ", dwell with nothing pending: execute()");
      for (int d = 0; d < dwells; ++d) {
        const detail::DwellRecord record = w_dwell(outer);
        require_route(record, detail::Route::in_place, "nothing pending (waveform)");
        add_dwell(still, outer, record.profile, false);
      }
      for (int d = 0; d < kWarmUp; ++d) {
        check(w.update_waveform(alternate[static_cast<std::size_t>(d % 2)]), w, "waveform");
        w_dwell(outer);
      }
      Table& changed = waveform_tables.emplace_back(what + ", dwell with the change: execute()");
      for (int d = 0; d < dwells; ++d) {
        check(w.update_waveform(alternate[static_cast<std::size_t>(d % 2)]), w, "waveform");
        const detail::DwellRecord record = w_dwell(outer);
        require_route(record, detail::Route::in_place, "a waveform change");
        add_dwell(changed, outer, record.profile, false);
      }
    };
    sim::SimulatorConfig coded = config;
    coded.capacity.max_chips = 64;
    std::vector<std::array<double, 2>> p4, twenty;
    for (int k = 0; k < 13; ++k) {
      const double phase = std::numbers::pi * k * (k - 13) / 13.0;
      p4.push_back({std::cos(phase), std::sin(phase)});
    }
    for (int k = 0; k < 20; ++k) {
      const double phase = std::numbers::pi * k * (k - 20) / 20.0;
      twenty.push_back({std::cos(phase), std::sin(phase)});
    }
    sim::Waveform same_count = coded.waveform, longer = coded.waveform;
    same_count.chips = p4;
    longer.chips = twenty;
    profile_waveform(coded, {same_count, coded.waveform}, "New chips of the same count (13)");
    profile_waveform(coded, {longer, coded.waveform}, "A code of another length (20, 13 chips)");
    sim::SimulatorConfig lfm = config;
    lfm.waveform.family = sim::WaveformFamily::lfm;
    lfm.waveform.duration_s = 13.0 / kSampleRate;
    lfm.waveform.bandwidth_hz = 10.0e6;
    sim::Waveform wider = lfm.waveform;
    wider.bandwidth_hz = 12.0e6;
    profile_waveform(lfm, {wider, lfm.waveform}, "An LFM bandwidth (12, 10 MHz)");

    std::vector<Table> antenna_tables;
    profile_antennas(n, dwells, config, tabled, field_h, antenna_tables);

    // What capacity.max_chips reserves: the device memory a Simulator holds after setup()
    // (cudaMemGetInfo) and setup()'s time, for several reservations (a 1 GiB device budget).
    Table reservation("setup() and device memory against capacity.max_chips (MiB in min)");
    for (const std::int64_t max_chips :
         {std::int64_t{0}, std::int64_t{100000}, std::int64_t{1000000}, std::int64_t{10000000}}) {
      sim::SimulatorConfig reserved = config;
      reserved.capacity.max_chips = max_chips;
      reserved.advanced.device_memory_budget_bytes = std::int64_t{1} << 30;
      const std::string label = "max_chips " + std::to_string(max_chips);
      for (int r = 0; r < kWarmUp + dwells / 4 + 1; ++r) {
        if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("synchronize");
        std::size_t free_before = 0, free_after = 0, total = 0;
        if (cudaMemGetInfo(&free_before, &total) != cudaSuccess)
          throw std::runtime_error("cudaMemGetInfo");
        Simulator s;
        Clock::time_point mark = Clock::now();
        check(s.setup(reserved), s, "setup (max_chips)");
        const double setup_ms = ms_since(mark);
        if (cudaMemGetInfo(&free_after, &total) != cudaSuccess)
          throw std::runtime_error("cudaMemGetInfo");
        if (r < kWarmUp) continue;
        reservation[label + ": setup()"].push_back(setup_ms);
        reservation[label + ": device MiB held after setup()"].push_back(
            (static_cast<double>(free_before) - static_cast<double>(free_after)) / 1048576.0);
      }
    }

    if (!detail::set_probe(simulator, force)) throw std::runtime_error("set_probe failed");
    Table rebuilt("Rebuilt dwell (forced rebuild, new knots every dwell): execute()");
    for (int d = 0; d < dwells; ++d) {
      const detail::DwellRecord record = dwell(true, outer);
      require_route(record, detail::Route::rebuilt, "rebuilt");
      add_dwell(rebuilt, outer, record.profile, true);
    }

    // The configuration of the first dwell, with and without its targets.
    detail::ConfigData data, empty;
    config::Error error{};
    check(detail::own_config(config, data, error), error, "own_config");
    detail::fit_capacity(data);
    empty = data;
    Targets first_targets(n);
    check(detail::own_targets(
              first_targets.knots(first.start, first.first_query_s, first.last_query_s),
              data.motions.size(),
              data.targets,
              error),
          error,
          "own_targets");
    detail::fit_capacity(data);
    const detail::DwellIdentity identity{first.start, config.timing.collection_id, 0};

    Table build("build_pipeline, step by step (the first dwell's configuration)");
    for (int r = 0; r < kWarmUp; ++r) profile_build(build, data, identity, false);
    for (int r = 0; r < dwells; ++r) profile_build(build, data, identity, true);

    Table configure("Session::configure, parts timed from outside (same configuration)");
    for (int r = 0; r < kWarmUp; ++r) profile_configure(configure, data, empty, identity, false);
    for (int r = 0; r < dwells; ++r) profile_configure(configure, data, empty, identity, true);

    cudaDeviceProp properties{};
    const char* gpu = "unknown";
    if (cudaGetDeviceProperties(&properties, 0) == cudaSuccess) gpu = properties.name;
    const char* visible = std::getenv("CUDA_VISIBLE_DEVICES");
    std::printf("curf::Simulator profile, N = %d targets x %d knots (with velocities)\n",
                n,
                kKnots);
    std::printf("GPU: %s (CUDA_VISIBLE_DEVICES=%s)\n", gpu, visible ? visible : "(unset)");
    std::printf(
        "config: %lld pulses x %lld samples, PRF 5 kHz, Barker-13 phase code, thermal noise,\n"
        "        scene.max_targets 1000, scene.max_knots 16; test build of the library\n"
        "method: steady_clock; median, min and max over %d samples after %d warm-ups per kind;\n"
        "        [syncs]: the span ends after the device or stream work it started completed\n",
        static_cast<long long>(kPulses),
        static_cast<long long>(kSamples),
        dwells,
        kWarmUp);
    rebuilt.print();
    in_place.print();
    unchanged.print();
    carrier.print();
    power.print();
    gain.print();
    prf.print();
    gate.print();
    count.print();
    for (const Table& shape : shapes) shape.print();
    steered_unchanged.print();
    beam.print();
    table_unchanged.print();
    table_beam.print();
    phase_in_place.print();
    phase_rebuilt.print();
    for (const Table& table : waveform_tables) table.print();
    for (const Table& table : antenna_tables) table.print();
    reservation.print();
    build.print();
    configure.print();
    return 0;
  }
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3) {
    std::fprintf(stderr, "usage: %s N [DWELLS]\n", argv[0]);
    return 2;
  }
  const int n = std::atoi(argv[1]);
  const int dwells = argc == 3 ? std::atoi(argv[2]) : 20;
  if (n < 0 || dwells < 1) {
    std::fprintf(stderr, "usage: %s N [DWELLS]\n", argv[0]);
    return 2;
  }
  try {
    return run(n, dwells);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "curf_simulator_profile: %s\n", error.what());
    return 1;
  }
}
