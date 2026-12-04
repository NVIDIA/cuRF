// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// rearm_check: closed-loop dwells through one prepared Session, driven by check_rearm.py.
//
//   rearm_check run PIPELINE CONTEXT PLAN --plugin LIB ...
//     Prepare once, run dwell 0, then for each dwell of PLAN re-arm and run it.
//   rearm_check refusals PIPELINE CONTEXT PLAN CAPACITY BLOCKER --plugin LIB ...
//     As `run` with PLAN's first dwell only, but every refused re-arm listed here is
//     tried on the way (before prepare, part way through dwell 0, with a block in flight,
//     too many targets, an unknown model, a model that is not a scene, an overlapping start,
//     chips of the wrong count, non-unit or non-finite chips, chips for an unknown model, a
//     model that is not a waveform or a repeated waveform, a writer's collection directory
//     BLOCKER that already exists, after close); each must fail with its code and message and
//     change nothing. The chip refusals carry PLAN's first update, so no part of it may apply.
//     PLAN's first dwell must name chips; before each later dwell, an update with different
//     valid chips is refused on another field (overlap, too many targets), so a leaked code
//     shows in that dwell's output.
//     A waveform that keeps IWaveform's default refuses check_chips and replace_chips.
//   rearm_check refused PIPELINE CONTEXT TEXT --plugin LIB ...
//     Prepare, then re-arm must fail with not_supported and a message containing TEXT.
//   rearm_check refused_dwell PIPELINE CONTEXT TEXT --plugin LIB ...
//     Prepare and run dwell 0; re-arm must then fail with invalid_argument and TEXT, twice,
//     leave the block headers unchanged, and the Session must close cleanly.
//   rearm_check refused_restage PIPELINE CONTEXT TEXT --plugin LIB ...
//     Prepare; Session::restage at 1 ms after the configured epoch must fail with not_supported
//     and TEXT, twice (a writer refuses it after the timeline has staged it), and leave the
//     block headers unchanged. Then run dwell 0, re-arm with no change and run dwell 1.
//   rearm_check refused_chips PIPELINE CONTEXT TEXT --plugin LIB ...
//     Prepare and run dwell 0; a re-arm with 13 unit chips for `waveform` must fail with
//     not_supported and TEXT. Then re-arm with no change and run dwell 1.
//   rearm_check stray PIPELINE CONTEXT TEXT --plugin LIB ...
//     Push, step and pull block 0 twice; re-arm must fail with invalid_argument and TEXT.
//   rearm_check motion_refusals PIPELINE CONTEXT PLAN --plugin LIB ...
//     Prepare and run dwell 0; then re-arms with PLAN's first update whose motions are
//     changed (an unknown model, a model without replaceable knots, a model named twice, more
//     knots than its knot_capacity, decreasing times, a quaternion off unit norm, a null knot
//     array) must each fail with their code and message and change nothing; then PLAN's dwells
//     run as `run` does.
//   rearm_check trajectory_refusals PIPELINE CONTEXT PLAN --plugin LIB ...
//     Prepare and run dwell 0; then re-arms with PLAN's first update whose trajectory is
//     changed (more targets than target_capacity, more knots than knot_capacity, decreasing
//     or repeated times, a nonfinite position or time, a position array or a velocity array
//     of the wrong size, a null knot array, no trajectory at all) must each fail with their
//     code and message and change nothing; then PLAN's dwells run as `run` does.
//   rearm_check refused_trajectory PIPELINE CONTEXT TEXT --plugin LIB ...
//     Prepare and run dwell 0; a re-arm of `scene` with a one-knot trajectory and no targets
//     must fail with invalid_argument and TEXT. Then re-arm with no change and run dwell 1.
//   rearm_check combined_refusals PIPELINE CONTEXT PLAN --plugin LIB ...
//     Run dwell 0 and every planned dwell but the last as `run` does. Before the last dwell
//     (which must carry no update), re-arms with PLAN's first update (a trajectory, motions
//     and chips, all different from the current ones) with exactly one of the three invalid
//     (too few chips, decreasing trajectory times, decreasing motion times) must each fail
//     with its message and change nothing; then the last dwell runs.
//   rearm_check apply_fault PIPELINE CONTEXT PLAN READONLY --plugin LIB ...
//     Run dwell 0, make the writer directory READONLY unwritable, and re-arm for PLAN's first
//     dwell: the writer's apply fails with io_error, which is latched, so push, step and a
//     second re-arm then return io_error too.
//   rearm_check params PIPELINE CONTEXT CASES --plugin LIB ...
//     Prepare and run dwell 0, then try each re-arm of CASES in order: one line per case,
//       case LABEL EXPECT ENTRIES TEXT...
//     where ENTRIES is a YAML (or JSON) file mapping model names to their whole parameter
//     objects (DwellUpdate::params; - for none) and EXPECT is ok, not_supported or
//     invalid_argument. An accepted re-arm runs its dwell; a refused one must have that code
//     and a message containing TEXT (the rest of the line).
//
// PLAN is text, one group per dwell after dwell 0:
//   dwell START_NS|default SCENE|- ANCHOR_NS COUNT
//   ID MODEL X Y Z VX VY VZ RCS      (COUNT target rows; MODEL is the Swerling model 0..4)
//   [chips WAVEFORM N RE IM ...]      (optional: N chips, each RE IM, read with strtod)
//   [motion MODEL EPOCH_NS N V A      (optional, repeated: N knots of MODEL; V, A are 0 or 1
//    T X Y Z [VX VY VZ] [QW QX QY QZ]  for velocities and attitudes, then N knot rows)]
//   [trajectory EPOCH_NS N V           (optional: the scene's trajectory knots, N times, then
//    T ... | X Y Z ... | [VX VY VZ ...]  COUNT x N position rows, then with V = 1 as many
//                                       velocity rows; the target rows' positions and
//                                       velocities are then unused)]
// A SCENE of - leaves the targets unchanged; without a chips line the code is unchanged;
// a model without a motion line keeps its knots.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulator/runtime/run_context.hpp>
#include <curf/simulator/runtime/session.hpp>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

using namespace curf;

namespace {
  struct Dwell {
    bool default_start = true;
    std::int64_t start_ns = 0;
    std::string scene;  // empty: targets unchanged
    std::int64_t anchor_ns = 0;
    std::vector<PointTarget> targets;
    std::string waveform;  // empty: the code is unchanged
    std::vector<c128> chips;
    struct Motion {
      std::string model;
      std::int64_t epoch_ns = 0;
      std::vector<double> times, positions, velocities, attitudes;
    };
    std::vector<Motion> motions;
    bool trajectory = false;
    std::int64_t knot_epoch_ns = 0;
    std::vector<double> knot_times, knot_positions, knot_velocities;
  };

  [[noreturn]] void die(const std::string& what, const Status& status) {
    std::fprintf(stderr,
                 "rearm_check: %s failed (code %d): %s\n",
                 what.c_str(),
                 static_cast<int>(status.code),
                 status.message ? status.message : "");
    std::exit(1);
  }

  [[noreturn]] void die(const std::string& what) {
    std::fprintf(stderr, "rearm_check: %s\n", what.c_str());
    std::exit(1);
  }

  std::string read(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) die("cannot read " + path);
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
  }

  std::vector<Dwell> read_plan(const std::string& path) {
    std::istringstream text(read(path));
    std::vector<Dwell> plan;
    std::string word;
    while (text >> word) {
      if (word == "chips") {
        // strtod rounds correctly, as the pipeline YAML's parser does.
        std::size_t count = 0;
        if (plan.empty() || !(text >> plan.back().waveform >> count)) die("plan: bad chips line");
        for (std::size_t i = 0; i < count; ++i) {
          std::string re, im;
          if (!(text >> re >> im)) die("plan: short chips line");
          plan.back().chips.emplace_back(std::strtod(re.c_str(), nullptr),
                                         std::strtod(im.c_str(), nullptr));
        }
        continue;
      }
      if (word == "motion") {
        Dwell::Motion motion;
        std::size_t count = 0;
        int velocities = 0, attitudes = 0;
        if (plan.empty() ||
            !(text >> motion.model >> motion.epoch_ns >> count >> velocities >> attitudes))
          die("plan: bad motion line");
        const auto value = [&](std::vector<double>& out) {
          std::string number;
          if (!(text >> number)) die("plan: short motion row");
          out.push_back(std::strtod(number.c_str(), nullptr));
        };
        for (std::size_t i = 0; i < count; ++i) {
          value(motion.times);
          for (int j = 0; j < 3; ++j) value(motion.positions);
          for (int j = 0; velocities && j < 3; ++j) value(motion.velocities);
          for (int j = 0; attitudes && j < 4; ++j) value(motion.attitudes);
        }
        plan.back().motions.push_back(std::move(motion));
        continue;
      }
      if (word == "trajectory") {
        std::size_t count = 0;
        int velocities = 0;
        if (plan.empty() || !(text >> plan.back().knot_epoch_ns >> count >> velocities))
          die("plan: bad trajectory line");
        Dwell& dwell = plan.back();
        dwell.trajectory = true;
        const auto values = [&](std::vector<double>& out, std::size_t n) {
          for (std::size_t i = 0; i < n; ++i) {
            std::string number;
            if (!(text >> number)) die("plan: short trajectory");
            out.push_back(std::strtod(number.c_str(), nullptr));
          }
        };
        values(dwell.knot_times, count);
        values(dwell.knot_positions, 3 * count * dwell.targets.size());
        if (velocities) values(dwell.knot_velocities, 3 * count * dwell.targets.size());
        continue;
      }
      if (word != "dwell") die("plan: expected dwell, got " + word);
      Dwell dwell;
      std::string start, scene;
      std::size_t count = 0;
      if (!(text >> start >> scene >> dwell.anchor_ns >> count)) die("plan: short dwell line");
      dwell.default_start = start == "default";
      if (!dwell.default_start) dwell.start_ns = std::stoll(start);
      if (scene != "-") dwell.scene = scene;
      for (std::size_t i = 0; i < count; ++i) {
        PointTarget target{};
        PointState& state = target.state;
        if (!(text >> target.target_id >> target.fluctuation_model >> state.position_m[0] >>
              state.position_m[1] >> state.position_m[2] >> state.velocity_m_per_s[0] >>
              state.velocity_m_per_s[1] >> state.velocity_m_per_s[2] >> state.effective_rcs_sqm))
          die("plan: short target row");
        dwell.targets.push_back(target);
      }
      plan.push_back(std::move(dwell));
    }
    return plan;
  }

  // The rearm call for one planned dwell.
  Status rearm(Session& session, const Dwell& dwell) {
    std::vector<DwellMotion> motions;
    for (const Dwell::Motion& motion : dwell.motions)
      motions.push_back({{motion.model.data(), motion.model.size()},
                         {{motion.epoch_ns},
                          motion.times,
                          motion.positions,
                          motion.velocities,
                          motion.attitudes}});
    DwellUpdate update{};
    update.motions = motions;
    if (!dwell.default_start) update.start = Epoch{dwell.start_ns};
    DwellTargets targets{{dwell.scene.data(), dwell.scene.size()},
                         {dwell.anchor_ns},
                         {dwell.targets.data(), dwell.targets.size()}};
    if (dwell.trajectory)
      targets.trajectory = TrajectoryKnots{{dwell.knot_epoch_ns},
                                           dwell.knot_times,
                                           dwell.knot_positions,
                                           dwell.knot_velocities};
    if (!dwell.scene.empty()) update.targets = {&targets, 1};
    const DwellChips chips{{dwell.waveform.data(), dwell.waveform.size()},
                           {dwell.chips.data(), dwell.chips.size()}};
    if (!dwell.waveform.empty()) update.chips = {&chips, 1};
    return session.rearm(update);
  }

  // A waveform that keeps IWaveform's default chip replacement.
  class FixedWaveform final : public IWaveform {
   public:
    ModelInfo info() const noexcept override { return {}; }
    Status prepare(const RunContext&) noexcept override { return success(); }
    std::int32_t count() const noexcept override { return 1; }
    WaveformInfo describe(std::uint32_t) const noexcept override { return {}; }
    Status form(std::uint32_t, WaveformForm&) const noexcept override { return success(); }
    Status samples(std::uint32_t, double, TensorView, const ExecCtx&) const noexcept override {
      return success();
    }
    Status spectrum(std::uint32_t,
                    const TensorView&,
                    TensorView,
                    const ExecCtx&) const noexcept override {
      return success();
    }
    Status phase(std::uint32_t,
                 const TensorView&,
                 TensorView,
                 const ExecCtx&) const noexcept override {
      return success();
    }
  };

  // Step and pull until `wanted` more blocks are pulled. Every pulled block is released at once.
  void drain_blocks(Session& session, std::size_t wanted) {
    for (std::size_t spins = 0; wanted; ++spins) {
      if (spins > 100000000) die("blocks never completed");
      const StepResult result = session.step();
      if (result.state == StepState::failed) die("step", result.status);
      for (;;) {
        CompletedBlock frame;
        const Status status = session.pull(frame);
        if (status.code == StatusCode::work_limit) break;
        if (!is_ok(status)) die("pull", status);
        if (!wanted) die("pulled more blocks than pushed");
        --wanted;
      }
    }
  }

  // Push one block, stepping and pulling while back pressure holds it.
  void push_block(Session& session, std::size_t index, std::size_t& outstanding) {
    BlockHeader header{};
    Status status = session.block_at(index, header);
    if (!is_ok(status)) die("block_at", status);
    for (;;) {
      const StepResult result = session.push(header);
      if (result.state == StepState::accepted) break;
      if (result.state != StepState::back_pressure) die("push", result.status);
      drain_blocks(session, 1);
      --outstanding;
    }
    ++outstanding;
  }

  // Push, step and pull every block of the current dwell.
  void run_dwell(Session& session) {
    std::size_t outstanding = 0;
    for (std::size_t i = 0; i < session.block_count(); ++i) push_block(session, i, outstanding);
    drain_blocks(session, outstanding);
  }

  // A re-arm refusal must have this code and contain this text.
  int expect_refusal(const char* label, Status status, StatusCode code, const char* text) {
    const std::string message = status.message ? status.message : "";
    const bool pass = status.code == code && message.find(text) != std::string::npos;
    std::printf("%s %s: code %d, \"%s\"\n",
                pass ? "PASS" : "FAIL",
                label,
                static_cast<int>(status.code),
                message.c_str());
    return pass ? 0 : 1;
  }

  // One re-arm of `rearm_check params`: its parameter entries, viewing `documents`.
  struct ParamsCase {
    std::string label, expect, text;
    std::vector<std::string> names;
    std::vector<DwellParams> entries;
  };

  struct DocumentFree {
    void operator()(config::Document* document) const noexcept {
      config::destroy_document(document);
    }
  };
  using DocumentPointer = std::unique_ptr<config::Document, DocumentFree>;

  // The cases of `rearm_check params`; the parsed entry files stay in `documents`.
  std::vector<ParamsCase> read_cases(const std::string& path,
                                     std::vector<DocumentPointer>& documents) {
    std::istringstream text(read(path));
    std::vector<ParamsCase> cases;
    std::string line;
    while (std::getline(text, line)) {
      if (line.empty()) continue;
      std::istringstream words(line);
      std::string word, entries;
      ParamsCase item;
      if (!(words >> word >> item.label >> item.expect >> entries) || word != "case")
        die("cases: bad line " + line);
      std::getline(words >> std::ws, item.text);
      if (entries != "-") {
        const std::string yaml = read(entries);
        config::Document* document = nullptr;
        config::Error error{};
        const Status status = config::parse_yaml_tree({yaml.data(), yaml.size()}, document, error);
        if (!is_ok(status)) die("cases: " + entries + ": " + error.message, status);
        documents.emplace_back(document);
        const Params& root = config::params(*document);
        if (root.kind != ParamKind::object) die("cases: " + entries + " is not a map");
        for (std::size_t i = 0; i < root.value.object.size; ++i) {
          const ParamEntry& entry = root.value.object.data[i];
          item.names.emplace_back(entry.name.data, entry.name.size);
          item.entries.push_back({entry.name, entry.value});
        }
      }
      cases.push_back(std::move(item));
    }
    return cases;
  }

  struct Setup {
    RunContextOwner context;  // outlives the session
    Session session;
    Setup() : session(options()) {}
    // Close the Session, then drain the run context before the Session is destroyed, as
    // curf-run does: the context synchronizes every stream that read its stores, and
    // without the drain it would do so in its own destructor, after the Session has
    // destroyed those streams (a crash after main returns).
    ~Setup() {
      (void)session.close();
      if (context.valid()) (void)context.drain();
    }
    static ComposerOptions options() {
      ComposerOptions value{};
      value.config.max_input_bytes = std::size_t{64} << 20;
      value.config.max_nodes = std::size_t{4} << 20;
      value.config.max_output_bytes = std::size_t{64} << 20;
      return value;
    }
  };

  void configure(Setup& setup,
                 const std::string& pipeline,
                 const std::string& context_path,
                 const std::vector<std::string>& plugins) {
    config::Error error{};
    for (const std::string& plugin : plugins) {
      const Status status = setup.session.load_plugin({plugin.c_str(), nullptr, false}, error);
      if (!is_ok(status))
        die("load_plugin " + plugin + " at " + error.path + ": " + error.message, status);
    }
    const std::string yaml = read(pipeline);
    Status status = setup.session.configure_yaml({yaml.data(), yaml.size()}, nullptr, 0, error);
    if (!is_ok(status))
      die(std::string("configure at ") + error.path + ": " + error.message, status);
    const std::string context_yaml = read(context_path);
    status = RunContextOwner::from_yaml({context_yaml.data(), context_yaml.size()},
                                        setup.context,
                                        error);
    if (!is_ok(status)) die("run context", status);
  }

  void prepare(Setup& setup) {
    RunContext run{};
    Status status = setup.context.context(run);
    if (!is_ok(status)) die("run context view", status);
    config::Error error{};
    status = setup.session.prepare(run, setup.context.owner(), error);
    if (!is_ok(status)) die(std::string("prepare at ") + error.path + ": " + error.message, status);
  }
}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(
        stderr,
        "usage: rearm_check run|refusals|refused|refused_dwell|refused_restage|refused_chips|"
        "stray|"
        "motion_refusals|trajectory_refusals|combined_refusals|refused_trajectory|apply_fault|"
        "params PIPELINE "
        "CONTEXT PLAN|TEXT|CASES [CAPACITY "
        "BLOCKER|READONLY] --plugin LIB "
        "...\n");
    return 2;
  }
  const std::string mode = argv[1], pipeline = argv[2], context = argv[3], fourth = argv[4];
  int next = 5;
  std::size_t capacity = 0;
  std::string extra;
  if (mode == "refusals") {
    if (argc < 7) die("refusals needs CAPACITY and BLOCKER");
    capacity = std::stoul(argv[next++]);
    extra = argv[next++];
  }
  if (mode == "apply_fault") {
    if (argc < 6) die("apply_fault needs READONLY");
    extra = argv[next++];
  }
  std::vector<std::string> plugins;
  for (int i = next; i < argc; ++i) {
    if (std::string(argv[i]) != "--plugin" || i + 1 >= argc)
      die("unknown argument " + std::string(argv[i]));
    plugins.emplace_back(argv[++i]);
  }

  Setup setup;
  Session& session = setup.session;
  configure(setup, pipeline, context, plugins);

  if (mode == "params") {
    std::vector<DocumentPointer> documents;
    const std::vector<ParamsCase> cases = read_cases(fourth, documents);
    prepare(setup);
    run_dwell(session);
    int failures = 0;
    for (const ParamsCase& item : cases) {
      DwellUpdate update{};
      update.params = item.entries;
      const Status status = session.rearm(update);
      if (item.expect == "ok") {
        if (!is_ok(status)) die("re-arm " + item.label, status);
        run_dwell(session);
        std::printf("PASS %s: accepted\n", item.label.c_str());
        continue;
      }
      StatusCode code = StatusCode::not_supported;
      if (item.expect == "invalid_argument")
        code = StatusCode::invalid_argument;
      else if (item.expect != "not_supported")
        die("cases: unknown EXPECT " + item.expect);
      failures += expect_refusal(item.label.c_str(), status, code, item.text.c_str());
    }
    const Status closed = session.close();
    if (!is_ok(closed)) die("close", closed);
    std::printf("%d parameter re-arm checks failed\n", failures);
    return failures ? 1 : 0;
  }

  if (mode == "refused") {
    prepare(setup);
    const int failures = expect_refusal("refused re-arm",
                                        session.rearm({}),
                                        StatusCode::not_supported,
                                        fourth.c_str());
    const Status closed = session.close();
    if (!is_ok(closed)) die("close", closed);
    return failures ? 1 : 0;
  }

  if (mode == "refused_dwell") {
    prepare(setup);
    run_dwell(session);
    BlockHeader before{}, after{};
    Status status = session.block_at(0, before);
    if (!is_ok(status)) die("block_at", status);
    int failures = 0;
    for (const char* label : {"refused re-arm after dwell 0", "repeated refused re-arm"})
      failures +=
          expect_refusal(label, session.rearm({}), StatusCode::invalid_argument, fourth.c_str());
    status = session.block_at(0, after);
    if (!is_ok(status)) die("block_at", status);
    if (after.epoch.gps_ns != before.epoch.gps_ns) {
      std::printf("FAIL the refused re-arm moved the block epochs\n");
      ++failures;
    }
    status = session.close();
    if (!is_ok(status)) die("close after a refused re-arm", status);
    return failures ? 1 : 0;
  }

  if (mode == "refused_chips") {
    prepare(setup);
    run_dwell(session);
    const std::vector<c128> unit(13, c128{1, 0});
    const DwellChips chips{{"waveform", 8}, {unit.data(), unit.size()}};
    DwellUpdate update{};
    update.chips = {&chips, 1};
    const int failures = expect_refusal("waveform without chip replacement",
                                        session.rearm(update),
                                        StatusCode::not_supported,
                                        fourth.c_str());
    Status status = session.rearm({});
    if (!is_ok(status)) die("valid rearm after the refused chips", status);
    run_dwell(session);
    status = session.close();
    if (!is_ok(status)) die("close", status);
    return failures ? 1 : 0;
  }

  if (mode == "refused_restage") {
    prepare(setup);
    BlockHeader before{}, after{};
    Status status = session.block_at(0, before);
    if (!is_ok(status)) die("block_at", status);
    DwellUpdate update{};
    update.start = Epoch{before.epoch.gps_ns + 1000000};
    int failures = 0;
    for (const char* label : {"restage of a pipeline with writers", "repeated restage"})
      failures +=
          expect_refusal(label, session.restage(update), StatusCode::not_supported, fourth.c_str());
    status = session.block_at(0, after);
    if (!is_ok(status)) die("block_at", status);
    if (after.epoch.gps_ns != before.epoch.gps_ns) {
      std::printf("FAIL the refused restage moved the block epochs\n");
      ++failures;
    }
    run_dwell(session);
    status = session.rearm({});
    if (!is_ok(status)) die("valid rearm after the refused restage", status);
    run_dwell(session);
    status = session.close();
    if (!is_ok(status)) die("close", status);
    return failures ? 1 : 0;
  }

  if (mode == "refused_trajectory") {
    prepare(setup);
    run_dwell(session);
    const double time = 0;
    DwellTargets targets{{"scene", 5}, {}, {}};
    targets.trajectory = TrajectoryKnots{{}, {&time, 1}, {}, {}};
    DwellUpdate update{};
    update.targets = {&targets, 1};
    const int failures = expect_refusal("a trajectory for a scene without one",
                                        session.rearm(update),
                                        StatusCode::invalid_argument,
                                        fourth.c_str());
    Status status = session.rearm({});
    if (!is_ok(status)) die("valid rearm after the refused trajectory", status);
    run_dwell(session);
    status = session.close();
    if (!is_ok(status)) die("close", status);
    return failures ? 1 : 0;
  }

  if (mode == "stray") {
    prepare(setup);
    for (int repeat = 0; repeat < 2; ++repeat) {
      std::size_t outstanding = 0;
      push_block(session, 0, outstanding);
      drain_blocks(session, outstanding);
    }
    const int failures = expect_refusal("block pushed twice",
                                        session.rearm({}),
                                        StatusCode::invalid_argument,
                                        fourth.c_str());
    const Status status = session.close();
    if (!is_ok(status)) die("close", status);
    return failures ? 1 : 0;
  }

  const std::vector<Dwell> plan = read_plan(fourth);
  if (mode == "apply_fault") {
    if (plan.empty()) die("apply_fault needs a planned dwell");
    prepare(setup);
    run_dwell(session);
    namespace fs = std::filesystem;
    fs::permissions(extra,
                    fs::perms::owner_write | fs::perms::group_write | fs::perms::others_write,
                    fs::perm_options::remove);
    int failures = expect_refusal("apply failure",
                                  rearm(session, plan.front()),
                                  StatusCode::io_error,
                                  "writer output");
    fs::permissions(extra, fs::perms::owner_write, fs::perm_options::add);
    BlockHeader header{};
    Status status = session.block_at(0, header);
    if (!is_ok(status)) die("block_at", status);
    const StepResult pushed = session.push(header);
    failures += expect_refusal("push after the latched fault",
                               pushed.state == StepState::failed ? pushed.status : success(),
                               StatusCode::io_error,
                               "");
    const StepResult stepped = session.step();
    failures += expect_refusal("step after the latched fault",
                               stepped.state == StepState::failed ? stepped.status : success(),
                               StatusCode::io_error,
                               "");
    failures += expect_refusal("re-arm after the latched fault",
                               session.rearm({}),
                               StatusCode::io_error,
                               "");
    status = session.close();
    std::printf("close after the latched fault: code %d\n", static_cast<int>(status.code));
    return failures ? 1 : 0;
  }
  if (mode == "motion_refusals") {
    if (plan.empty() || plan.front().motions.empty())
      die("motion_refusals needs motions in its first planned dwell");
    prepare(setup);
    run_dwell(session);
    BlockHeader first{};
    Status status = session.block_at(0, first);
    if (!is_ok(status)) die("block_at", status);
    int failures = 0;
    const auto refuse = [&](const char* label, Dwell changed, StatusCode code, const char* text) {
      failures += expect_refusal(label, rearm(session, changed), code, text);
    };
    const Dwell& dwell = plan.front();
    Dwell changed = dwell;
    changed.motions.front().model = "nope";
    refuse("motions for an unknown model",
           changed,
           StatusCode::invalid_argument,
           "re-arm motions name no model 'nope'");
    changed = dwell;
    changed.motions.front().model = "timeline";
    refuse("motions for a model that is not a motion",
           changed,
           StatusCode::invalid_argument,
           "timeline: re-arm motions need a model with replaceable knots");
    changed = dwell;
    changed.motions.front().model = "kinematics_linear";
    refuse("motions for a linear motion",
           changed,
           StatusCode::invalid_argument,
           "kinematics_linear: re-arm motions need a model with replaceable knots");
    changed = dwell;
    changed.motions.push_back(dwell.motions.front());
    refuse("motions naming a model twice",
           changed,
           StatusCode::invalid_argument,
           "re-arm motions repeat this model");
    changed = dwell;
    {
      Dwell::Motion& motion = changed.motions.back();
      const std::size_t count = motion.times.size();
      for (std::size_t i = 0; i < 64; ++i) {
        motion.times.push_back(motion.times.back() + 1e-3);
        for (int j = 0; j < 3; ++j)
          motion.positions.push_back(motion.positions[3 * (count - 1) + j]);
        for (int j = 0; j < 3 && !motion.velocities.empty(); ++j)
          motion.velocities.push_back(motion.velocities[3 * (count - 1) + j]);
        for (int j = 0; j < 4 && !motion.attitudes.empty(); ++j)
          motion.attitudes.push_back(motion.attitudes[4 * (count - 1) + j]);
      }
    }
    refuse("more knots than knot_capacity",
           changed,
           StatusCode::work_limit,
           "exceeds its knot_capacity");
    changed = dwell;
    std::swap(changed.motions.back().times[0], changed.motions.back().times[1]);
    refuse("decreasing knot times",
           changed,
           StatusCode::invalid_argument,
           "times must increase strictly");
    changed = dwell;
    for (Dwell::Motion& motion : changed.motions)
      if (!motion.attitudes.empty()) motion.attitudes[0] *= 1.01;
    refuse("a quaternion off unit norm",
           changed,
           StatusCode::invalid_argument,
           "norm must be within 1e-3 of 1");
    {
      std::vector<DwellMotion> motions;
      const Dwell::Motion& motion = dwell.motions.front();
      motions.push_back({{motion.model.data(), motion.model.size()},
                         {{motion.epoch_ns},
                          motion.times,
                          {static_cast<const double*>(nullptr), motion.positions.size()},
                          {},
                          {}}});
      DwellUpdate update{};
      update.motions = motions;
      failures += expect_refusal("a null knot array",
                                 session.rearm(update),
                                 StatusCode::invalid_argument,
                                 "re-arm motion entry is invalid");
    }
    BlockHeader unchanged{};
    status = session.block_at(0, unchanged);
    if (!is_ok(status) || unchanged.epoch.gps_ns != first.epoch.gps_ns) {
      std::printf("FAIL a refused re-arm moved the block epochs\n");
      ++failures;
    }
    for (std::size_t k = 0; k < plan.size(); ++k) {
      status = rearm(session, plan[k]);
      if (!is_ok(status)) die("rearm for dwell " + std::to_string(k + 1), status);
      run_dwell(session);
    }
    status = session.close();
    if (!is_ok(status)) die("close", status);
    std::printf("%d motion refusal checks failed\n", failures);
    return failures ? 1 : 0;
  }
  if (mode == "trajectory_refusals") {
    if (plan.empty() || !plan.front().trajectory)
      die("trajectory_refusals needs a trajectory in its first planned dwell");
    prepare(setup);
    run_dwell(session);
    BlockHeader first{};
    Status status = session.block_at(0, first);
    if (!is_ok(status)) die("block_at", status);
    int failures = 0;
    const auto refuse = [&](const char* label, Dwell changed, StatusCode code, const char* text) {
      failures += expect_refusal(label, rearm(session, changed), code, text);
    };
    const Dwell& dwell = plan.front();
    const std::size_t knots = dwell.knot_times.size();
    Dwell changed = dwell;
    // Each target repeated until there are more than any capacity this test uses (64).
    while (changed.targets.size() <= 64) {
      changed.targets.push_back(dwell.targets.front());
      changed.targets.back().target_id = 1000 + changed.targets.size();
      changed.knot_positions.insert(changed.knot_positions.end(),
                                    dwell.knot_positions.begin(),
                                    dwell.knot_positions.begin() + std::ptrdiff_t(3 * knots));
      if (!dwell.knot_velocities.empty())
        changed.knot_velocities.insert(changed.knot_velocities.end(),
                                       dwell.knot_velocities.begin(),
                                       dwell.knot_velocities.begin() + std::ptrdiff_t(3 * knots));
    }
    refuse("more trajectory targets than target_capacity",
           changed,
           StatusCode::work_limit,
           "scene: point trajectory target count exceeds capacity");
    changed = dwell;
    {
      // 64 more knots per target, after the last, each target's rows extended in place.
      const std::size_t more = knots + 64;
      std::vector<double> times = dwell.knot_times, positions, velocities;
      for (std::size_t k = knots; k < more; ++k) times.push_back(times.back() + 1e-3);
      for (std::size_t i = 0; i < dwell.targets.size(); ++i)
        for (std::size_t k = 0; k < more; ++k)
          for (std::size_t j = 0; j < 3; ++j) {
            const std::size_t from = 3 * (i * knots + std::min(k, knots - 1)) + j;
            positions.push_back(dwell.knot_positions[from]);
            if (!dwell.knot_velocities.empty()) velocities.push_back(dwell.knot_velocities[from]);
          }
      changed.knot_times = times;
      changed.knot_positions = positions;
      changed.knot_velocities = velocities;
    }
    refuse("more knots than knot_capacity",
           changed,
           StatusCode::work_limit,
           "scene: point scene trajectory knot count exceeds its knot_capacity");
    changed = dwell;
    std::swap(changed.knot_times[0], changed.knot_times[1]);
    refuse("decreasing knot times",
           changed,
           StatusCode::invalid_argument,
           "trajectory times must increase strictly");
    changed = dwell;
    changed.knot_times[1] = changed.knot_times[0];
    refuse("repeated knot times",
           changed,
           StatusCode::invalid_argument,
           "trajectory times must increase strictly");
    changed = dwell;
    changed.knot_positions.back() = std::numeric_limits<double>::quiet_NaN();
    refuse("a NaN knot position", changed, StatusCode::invalid_argument, "knots must be finite");
    changed = dwell;
    changed.knot_times.back() = std::numeric_limits<double>::infinity();
    refuse("an infinite knot time", changed, StatusCode::invalid_argument, "knots must be finite");
    changed = dwell;
    changed.knot_positions.pop_back();
    refuse("a short position array",
           changed,
           StatusCode::invalid_argument,
           "positions need three values per target and knot");
    changed = dwell;
    changed.knot_velocities.assign(3 * knots * dwell.targets.size() + 3, 0.0);
    refuse("a long velocity array",
           changed,
           StatusCode::invalid_argument,
           "velocities need three values per target and knot");
    changed = dwell;
    changed.trajectory = false;
    refuse("plain targets for a trajectory scene",
           changed,
           StatusCode::invalid_argument,
           "scene: point scene has trajectory targets");
    {
      DwellTargets targets{{"scene", 5}, {}, {dwell.targets.data(), dwell.targets.size()}};
      targets.trajectory =
          TrajectoryKnots{{dwell.knot_epoch_ns},
                          dwell.knot_times,
                          {static_cast<const double*>(nullptr), dwell.knot_positions.size()},
                          {}};
      DwellUpdate update{};
      update.targets = {&targets, 1};
      failures += expect_refusal("a null knot array",
                                 session.rearm(update),
                                 StatusCode::invalid_argument,
                                 "knot arrays are invalid");
    }
    BlockHeader unchanged{};
    status = session.block_at(0, unchanged);
    if (!is_ok(status) || unchanged.epoch.gps_ns != first.epoch.gps_ns) {
      std::printf("FAIL a refused re-arm moved the block epochs\n");
      ++failures;
    }
    for (std::size_t k = 0; k < plan.size(); ++k) {
      status = rearm(session, plan[k]);
      if (!is_ok(status)) die("rearm for dwell " + std::to_string(k + 1), status);
      run_dwell(session);
    }
    status = session.close();
    if (!is_ok(status)) die("close", status);
    std::printf("%d trajectory refusal checks failed\n", failures);
    return failures ? 1 : 0;
  }
  if (mode == "combined_refusals") {
    if (plan.size() < 2 || !plan.front().trajectory || plan.front().motions.empty() ||
        plan.front().chips.empty() || !plan.back().scene.empty() || !plan.back().motions.empty() ||
        !plan.back().waveform.empty())
      die("combined_refusals needs a trajectory, motions and chips in its first planned dwell "
          "and no update in its last");
    prepare(setup);
    run_dwell(session);
    Status status = success();
    for (std::size_t k = 0; k + 1 < plan.size(); ++k) {
      status = rearm(session, plan[k]);
      if (!is_ok(status)) die("rearm for dwell " + std::to_string(k + 1), status);
      run_dwell(session);
    }
    // Before the last dwell, which keeps the knots and code it has, re-arms with the first
    // dwell's trajectory, motions and chips (valid, and different from the current ones),
    // with exactly one of the three made invalid: a part that leaked would change the last
    // dwell's bytes.
    BlockHeader first{};
    status = session.block_at(0, first);
    if (!is_ok(status)) die("block_at", status);
    int failures = 0;
    Dwell dwell = plan.front();
    dwell.default_start = plan.back().default_start;
    dwell.start_ns = plan.back().start_ns;
    Dwell changed = dwell;
    changed.chips.pop_back();
    failures += expect_refusal("invalid chips with valid knots and trajectory",
                               rearm(session, changed),
                               StatusCode::invalid_argument,
                               "chip count");
    changed = dwell;
    std::swap(changed.knot_times[0], changed.knot_times[1]);
    failures += expect_refusal("an invalid trajectory with valid motions and chips",
                               rearm(session, changed),
                               StatusCode::invalid_argument,
                               "point scene trajectory times must increase strictly");
    changed = dwell;
    std::swap(changed.motions.front().times[0], changed.motions.front().times[1]);
    failures += expect_refusal("invalid motions with a valid trajectory and chips",
                               rearm(session, changed),
                               StatusCode::invalid_argument,
                               "sampled motion times must increase strictly");
    BlockHeader unchanged{};
    status = session.block_at(0, unchanged);
    if (!is_ok(status) || unchanged.epoch.gps_ns != first.epoch.gps_ns) {
      std::printf("FAIL a refused re-arm moved the block epochs\n");
      ++failures;
    }
    status = rearm(session, plan.back());
    if (!is_ok(status)) die("rearm for the last dwell", status);
    run_dwell(session);
    status = session.close();
    if (!is_ok(status)) die("close", status);
    std::printf("%d combined refusal checks failed\n", failures);
    return failures ? 1 : 0;
  }
  if (mode == "run") {
    prepare(setup);
    run_dwell(session);
    for (std::size_t k = 0; k < plan.size(); ++k) {
      const Status status = rearm(session, plan[k]);
      if (!is_ok(status)) die("rearm for dwell " + std::to_string(k + 1), status);
      run_dwell(session);
    }
    const Status closed = session.close();
    if (!is_ok(closed)) die("close", closed);
    std::printf("ran %zu dwells\n", plan.size() + 1);
    return 0;
  }
  if (mode != "refusals" || plan.empty()) die("unknown mode or empty plan");

  int failures = 0;
  failures +=
      expect_refusal("before prepare", session.rearm({}), StatusCode::invalid_argument, "prepared");
  prepare(setup);

  // Dwell 0, with a refusal after its first block (partly pushed) and with its last block
  // in flight (every block pushed, one not yet pulled).
  const std::size_t blocks = session.block_count();
  if (blocks < 2) die("refusals needs at least two blocks per dwell");
  for (std::size_t i = 0; i < blocks; ++i) {
    std::size_t outstanding = 0;
    push_block(session, i, outstanding);
    if (i + 1 == blocks)
      failures += expect_refusal("block in flight",
                                 session.rearm({}),
                                 StatusCode::invalid_argument,
                                 "quiescent Session");
    drain_blocks(session, outstanding);
    if (i == 0)
      failures += expect_refusal("partly pushed dwell",
                                 session.rearm({}),
                                 StatusCode::invalid_argument,
                                 "quiescent Session");
  }

  BlockHeader first{};
  Status status = session.block_at(0, first);
  if (!is_ok(status)) die("block_at", status);
  const Dwell& dwell = plan.front();
  const std::string scene = dwell.scene.empty() ? std::string("scene") : dwell.scene;

  std::vector<PointTarget> crowd(capacity + 1,
                                 dwell.targets.empty() ? PointTarget{} : dwell.targets.front());
  for (std::size_t i = 0; i < crowd.size(); ++i) crowd[i].target_id = 100 + i;
  DwellTargets crowded{{scene.data(), scene.size()}, first.epoch, {crowd.data(), crowd.size()}};
  DwellUpdate update{};
  update.targets = {&crowded, 1};
  failures +=
      expect_refusal("too many targets", session.rearm(update), StatusCode::work_limit, "capacity");

  DwellTargets unknown{{"nope", 4}, first.epoch, {dwell.targets.data(), dwell.targets.size()}};
  update.targets = {&unknown, 1};
  failures += expect_refusal("unknown model name",
                             session.rearm(update),
                             StatusCode::invalid_argument,
                             "no model 'nope'");

  DwellTargets wrong{{"timeline", 8}, first.epoch, {dwell.targets.data(), dwell.targets.size()}};
  update.targets = {&wrong, 1};
  failures += expect_refusal("model that is not a scene",
                             session.rearm(update),
                             StatusCode::invalid_argument,
                             "point scene");

  update = {};
  update.start = Epoch{first.epoch.gps_ns + 1000};
  failures += expect_refusal("overlapping start",
                             session.rearm(update),
                             StatusCode::invalid_argument,
                             "overlap");

  // Chip refusals, each carrying the planned dwell's whole update (start, targets and
  // a valid code) except for its chips: nothing of it may apply.
  if (dwell.chips.empty()) die("refusals needs planned chips for its first dwell");
  const std::size_t chip_count = dwell.chips.size();
  const auto refuse_chips = [&](const char* label,
                                std::string_view waveform,
                                std::vector<c128> chips,
                                StatusCode code,
                                const char* text,
                                bool repeat = false) {
    Dwell changed = dwell;
    changed.waveform = waveform;
    changed.chips = std::move(chips);
    DwellUpdate request{};
    if (!changed.default_start) request.start = Epoch{changed.start_ns};
    const DwellTargets targets{{changed.scene.data(), changed.scene.size()},
                               {changed.anchor_ns},
                               {changed.targets.data(), changed.targets.size()}};
    if (!changed.scene.empty()) request.targets = {&targets, 1};
    const DwellChips entries[2] = {
        {{changed.waveform.data(), changed.waveform.size()},
         {changed.chips.data(), changed.chips.size()}},
        {{dwell.waveform.data(), dwell.waveform.size()}, {dwell.chips.data(), chip_count}}};
    request.chips = {entries, repeat ? 2u : 1u};
    return expect_refusal(label, session.rearm(request), code, text);
  };
  const std::string& waveform = dwell.waveform;
  std::vector<c128> chips = dwell.chips;
  chips.pop_back();
  failures +=
      refuse_chips("too few chips", waveform, chips, StatusCode::invalid_argument, "chip count");
  chips = dwell.chips;
  chips.push_back(chips.front());
  failures +=
      refuse_chips("too many chips", waveform, chips, StatusCode::invalid_argument, "chip count");
  failures += refuse_chips("no chips", waveform, {}, StatusCode::invalid_argument, "chip count");
  chips = dwell.chips;
  chips[chip_count / 2] *= 1 + 1e-9;
  failures += refuse_chips("non-unit chip",
                           waveform,
                           chips,
                           StatusCode::invalid_argument,
                           "unit magnitude");
  chips = dwell.chips;
  chips[chip_count - 1] = c128{0, 0};
  failures +=
      refuse_chips("zero chip", waveform, chips, StatusCode::invalid_argument, "unit magnitude");
  chips = dwell.chips;
  chips[1] = c128{std::numeric_limits<double>::quiet_NaN(), 0};
  failures += refuse_chips("NaN chip", waveform, chips, StatusCode::invalid_argument, "finite");
  chips = dwell.chips;
  chips[0] = c128{0, std::numeric_limits<double>::infinity()};
  failures +=
      refuse_chips("infinite chip", waveform, chips, StatusCode::invalid_argument, "finite");
  failures += refuse_chips("chips for an unknown model",
                           "nope",
                           dwell.chips,
                           StatusCode::invalid_argument,
                           "chips name no model 'nope'");
  failures += refuse_chips("chips for a model that is not a waveform",
                           "timeline",
                           dwell.chips,
                           StatusCode::invalid_argument,
                           "need a waveform");
  failures += refuse_chips("chips repeating a waveform",
                           waveform,
                           dwell.chips,
                           StatusCode::invalid_argument,
                           "repeat this waveform",
                           true);
  BlockHeader after_chips{};
  status = session.block_at(0, after_chips);
  if (!is_ok(status) || after_chips.epoch.gps_ns != first.epoch.gps_ns) {
    std::printf("FAIL a refused chip re-arm moved the block epochs\n");
    ++failures;
  }

  // IWaveform's defaults refuse; the composer reports such a refusal as any other.
  FixedWaveform fixed;
  failures += expect_refusal("IWaveform::check_chips default",
                             fixed.check_chips(0, dwell.chips),
                             StatusCode::not_supported,
                             "chip replacement");
  failures += expect_refusal("IWaveform::replace_chips default",
                             fixed.replace_chips(0, dwell.chips),
                             StatusCode::not_supported,
                             "chip replacement");

  // A refusal after the timeline has staged its restart: the writer's next collection
  // directory already exists. Nothing may change; the valid re-arm follows its removal.
  std::filesystem::create_directory(extra);
  failures += expect_refusal("existing collection directory",
                             rearm(session, dwell),
                             StatusCode::invalid_argument,
                             "already exists");
  BlockHeader unchanged{};
  status = session.block_at(0, unchanged);
  if (!is_ok(status) || unchanged.epoch.gps_ns != first.epoch.gps_ns) {
    std::printf("FAIL the refused re-arm moved the block epochs\n");
    ++failures;
  }
  std::filesystem::remove(extra);

  // The valid re-arm and its dwell, which must equal a run without the refusals.
  status = rearm(session, dwell);
  if (!is_ok(status)) die("valid rearm after refusals", status);
  run_dwell(session);

  // Every later planned dwell keeps its code unless it names one. Before each, an update
  // with valid but different chips (the conjugate code) is refused on another field (an
  // overlapping start, then too many targets): a leaked replacement would change that
  // dwell's bytes, which check_rearm.py compares with a run without the refusals.
  for (std::size_t k = 1; k < plan.size(); ++k) {
    const Dwell& next = plan[k];
    BlockHeader current{};
    status = session.block_at(0, current);
    if (!is_ok(status)) die("block_at", status);
    std::vector<c128> other(dwell.chips);
    for (c128& chip : other) chip = cuda::std::conj(chip);
    Dwell leaked = next;
    leaked.waveform = dwell.waveform;
    leaked.chips = other;
    leaked.default_start = false;
    leaked.start_ns = current.epoch.gps_ns + 1000;
    failures += expect_refusal("different chips with an overlapping start",
                               rearm(session, leaked),
                               StatusCode::invalid_argument,
                               "overlap");
    leaked = next;
    leaked.waveform = dwell.waveform;
    leaked.chips = other;
    leaked.scene = scene;
    leaked.anchor_ns = current.epoch.gps_ns;
    leaked.targets = crowd;
    failures += expect_refusal("different chips with too many targets",
                               rearm(session, leaked),
                               StatusCode::work_limit,
                               "capacity");
    status = rearm(session, next);
    if (!is_ok(status)) die("valid rearm for dwell " + std::to_string(k + 1), status);
    run_dwell(session);
  }
  status = session.close();
  if (!is_ok(status)) die("close", status);
  failures +=
      expect_refusal("after close", session.rearm({}), StatusCode::invalid_argument, "prepared");
  std::printf("%d refusal checks failed\n", failures);
  return failures ? 1 : 0;
}
