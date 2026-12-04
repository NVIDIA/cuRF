// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Session::restage: the configured dwell staged again before any block of it was pushed.
 *
 * The pipeline is tests/simulator/reference_pd.yaml (a phase-coded pulse-Doppler radar with a
 * trajectory point scene, a sampled platform and receiver noise), run through
 * Session::configure_yaml with the simulation types registered as built-ins. The helpers of
 * tests/simulator/support.hpp run the dwells and compare them byte for byte (samples, pulse
 * times, noise power and dwell start), and the block headers are compared field by field.
 *
 * Each check is one CTest (session.restage.<check>), selected by its name on the command line:
 * - equivalence: a freshly prepared Session (nothing pushed, so quiescent) restaged at another
 *   start with new trajectory targets, platform knots and chips runs the dwell of a pipeline
 *   configured for that start with them, and a re-arm after it gives that pipeline's next
 *   dwell (collection 2, the IDs moved by 64); a restage before the configured epoch; two
 *   restages in a row, the second one counting; a restage without a start keeps the epoch.
 * - refusals: restage before prepare and after close, after a block was pushed (mid-dwell and
 *   after the whole dwell), after a re-arm, with targets naming an unknown model, with a
 *   receive effect without ICollectionStart (test_effects.hpp; not_supported), with valid
 *   targets, knots and a start but
 *   chips of the wrong count, and, after the timeline has staged the restage, with block
 *   epochs that would leave the Epoch range, each refused with its code and message; the
 *   dwells after the refusals (and their re-arms) equal the dwells without them, so the check
 *   phase changed nothing. The signal and detection writers' refusal of a restage, which also
 *   comes after the timeline has staged it, is in session_rearm.refusals.
 */
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>

#include "support.hpp"
#include "test_effects.hpp"

namespace {
  using namespace simtest;

  constexpr std::int64_t kDwellNs = 6400000;  // 64 pulses at 10 kHz

  // The block headers of two dwells are equal, field by field.
  void same_headers(const Dwell& a, const Dwell& b, const std::string& label) {
    require(a.headers.size() == b.headers.size(), label + ": block counts differ");
    for (std::size_t i = 0; i < a.headers.size(); ++i) {
      const BlockHeader &x = a.headers[i], &y = b.headers[i];
      require(x.contract == y.contract && x.run_id == y.run_id && x.scenario_id == y.scenario_id &&
                  x.receiver_id == y.receiver_id && x.presence == y.presence &&
                  x.block_index == y.block_index && x.window_begin == y.window_begin &&
                  x.window_count == y.window_count && x.tx_count == y.tx_count &&
                  x.epoch.gps_ns == y.epoch.gps_ns && x.scene_version == y.scene_version &&
                  x.provenance_hash == y.provenance_hash,
              label + ": block " + std::to_string(i) + " header differs");
    }
  }

  void same_dwell(const Dwell& a, const Dwell& b, const std::string& label) {
    same(a, b, label);
    same_headers(a, b, label);
  }

  // New trajectories (two targets with derived velocities on knots from -10 ms to +40 ms), a
  // moving platform over the same span, and a 13-chip P4 code.
  struct Change {
    std::vector<double> times{-0.01, 0.0, 0.01, 0.02, 0.04};
    std::vector<std::array<double, 3>> a{{799.0, 10.0, 5.0},
                                         {800.0, 10.5, 5.0},
                                         {801.0, 11.0, 5.0},
                                         {802.0, 11.5, 5.0},
                                         {804.0, 12.5, 5.0}};
    std::vector<std::array<double, 3>> b{{1400.5, -50.0, 0.0},
                                         {1400.0, -50.0, 0.0},
                                         {1399.5, -50.0, 0.0},
                                         {1399.0, -50.0, 0.0},
                                         {1398.0, -50.0, 0.0}};
    std::vector<std::array<double, 3>> platform_positions{{-0.2, 0.1, 0.0},
                                                          {0.0, 0.1, 0.0},
                                                          {0.2, 0.15, 0.0},
                                                          {0.4, 0.2, 0.0},
                                                          {0.8, 0.3, 0.0}};
    std::vector<sim::TargetTrajectory> targets;
    std::vector<std::array<double, 2>> code;
    Change() {
      sim::TargetTrajectory t;
      t.id = 5;
      t.rcs_sqm = 8.0;
      t.fluctuation = sim::Fluctuation::swerling_1;
      t.position_m = a;
      targets.push_back(t);
      t.id = 6;
      t.rcs_sqm = 3.0;
      t.fluctuation = sim::Fluctuation::swerling_2;
      t.coefficient = {0.6, 0.8};
      t.position_m = b;
      targets.push_back(t);
      for (int i = 0; i < 13; ++i) {
        const double phase = 3.14159265358979323846 * i * i / 13 - 3.14159265358979323846 * i;
        code.push_back({std::cos(phase), std::sin(phase)});
      }
    }
    Change(const Change&) = delete;
    Change& operator=(const Change&) = delete;

    sim::TargetUpdate update() const { return {{Epoch{kEpoch}, times}, targets}; }
    sim::PlatformTrajectory platform() const {
      return {{Epoch{kEpoch}, times}, platform_positions, {}, {}};
    }
    std::vector<c128> chips() const {
      std::vector<c128> values;
      for (const auto& chip : code) values.emplace_back(chip[0], chip[1]);
      return values;
    }
    // The restage (or re-arm) that carries all three, starting at `start`.
    Rearm all(std::optional<Epoch> start) const { return {start, chips(), update(), platform()}; }
    // The reference pipeline's values for all three.
    Overrides overrides() const {
      std::string text = "[";
      for (std::size_t i = 0; i < code.size(); ++i)
        text += (i ? ", [" : "[") + real(code[i][0]) + ", " + real(code[i][1]) + "]";
      return {{"models.scene.params.trajectory", trajectory_yaml(update())},
              {"models.platform", platform_yaml(platform())},
              {"models.waveform.params.chips", text + "]"}};
    }
  };

  Overrides with(Overrides edits, const Overrides& more) {
    edits.insert(edits.end(), more.begin(), more.end());
    return edits;
  }

  // One configured and prepared Session of reference_pd.yaml (with `overrides`) and its run
  // context; `run` runs the dwell its blocks describe.
  class Prepared {
   public:
    explicit Prepared(const Overrides& overrides = {}) {
      ComposerOptions options;
      options.builtins = with_test_effects;
      session_ = std::make_unique<Session>(options);
      configure(overrides);
      prepare();
    }
    Prepared(const Prepared&) = delete;
    Prepared& operator=(const Prepared&) = delete;
    ~Prepared() {
      (void)session_->close();
      (void)context_.drain();
    }

    Session& session() { return *session_; }
    Dwell run() {
      Dwell dwell;
      run_reference_dwell(*session_, 64, 1, 256, 0, dwell);
      return dwell;
    }

   private:
    void configure(const Overrides& overrides) {
      const std::string text = reference_yaml();
      std::vector<CompositionOverride> edits;
      for (const auto& [path, value] : overrides)
        edits.push_back({{path.data(), path.size()}, {value.data(), value.size()}});
      config::Error error{};
      require(is_ok(session_->configure_yaml({text.data(), text.size()},
                                             edits.data(),
                                             edits.size(),
                                             error)),
              std::string("configure: ") + error.path + ": " + error.message);
    }
    void prepare() {
      const std::string context_text = context_yaml();
      config::Error error{};
      require(is_ok(RunContextOwner::from_yaml({context_text.data(), context_text.size()},
                                               context_,
                                               error)),
              std::string("context: ") + error.message);
      require(is_ok(Stream::create(0, stream_)), "stream");
      require(is_ok(session_->set_consumer_streams({&stream_, 1})), "consumer streams");
      RunContext run{};
      require(is_ok(context_.context(run)), "context view");
      require(is_ok(session_->prepare(run, context_.owner(), error)),
              std::string("prepare: ") + error.path + ": " + error.message);
    }

    Stream stream_;
    RunContextOwner context_;
    std::unique_ptr<Session> session_;
  };

  void restaged(Session& session, const Rearm& step, const std::string& label) {
    UpdateArrays arrays;
    const Status status = session.restage(update_of(step, arrays));
    require(is_ok(status), label + ": " + (status.message ? status.message : ""));
  }

  void rearmed(Session& session, const Rearm& step, const std::string& label) {
    UpdateArrays arrays;
    const Status status = session.rearm(update_of(step, arrays));
    require(is_ok(status), label + ": " + (status.message ? status.message : ""));
  }

  // `status` is a refusal with `code` whose message contains `text`.
  void refused(Status status, StatusCode code, const std::string& text, const std::string& label) {
    const std::string message = status.message ? status.message : "";
    require(status.code == code && message.find(text) != std::string::npos,
            label + ": expected a refusal containing \"" + text + "\", got \"" + message + "\"");
    std::printf("%s: refused (%s)\n", label.c_str(), message.c_str());
  }

  void equivalence() {
    const Change change;
    // A later start with new targets, knots and chips, then a re-arm to the next dwell.
    const Epoch later{kEpoch + 1234567};
    std::vector<Dwell> dwells;
    {
      Prepared prepared;
      restaged(prepared.session(), change.all(later), "restage at a later start");
      dwells.push_back(prepared.run());
      rearmed(prepared.session(), {}, "re-arm after the restage");
      dwells.push_back(prepared.run());
    }
    const std::vector<Dwell> fresh =
        run_reference(with(identity_overrides(1, 0, later.gps_ns), change.overrides()),
                      64,
                      1,
                      256,
                      {Rearm{}});
    same_dwell(dwells[0], fresh[0], "restaged dwell against a pipeline configured for it");
    same_dwell(dwells[1], fresh[1], "the re-arm after a restage against the configured one's");
    same_dwell(
        dwells[1],
        run_reference(with(identity_overrides(2, 64, later.gps_ns + kDwellNs), change.overrides()),
                      64,
                      1,
                      256)
            .front(),
        "the re-arm after a restage against a fresh dwell 1");
    signal_present(dwells[0], "restaged dwell");
    // The restage changed the dwell: the configured dwell differs.
    require(dwells[0].iq != run_reference({}, 64, 1, 256).front().iq,
            "the restage changed nothing");
    std::printf("restage at a later start, then a re-arm: equal to configured pipelines\n");

    // Before the configured epoch: any start is accepted.
    const Epoch earlier{kEpoch - 3000000};
    {
      Prepared prepared;
      restaged(prepared.session(), change.all(earlier), "restage at an earlier start");
      same_dwell(prepared.run(),
                 run_reference(with(identity_overrides(1, 0, earlier.gps_ns), change.overrides()),
                               64,
                               1,
                               256)
                     .front(),
                 "restage at an earlier start");
    }
    std::printf("restage before the configured epoch: equal to a configured pipeline\n");

    // Two restages: the second replaces the first (start and targets), keeping the first's
    // platform knots and chips, which it does not name.
    {
      Prepared prepared;
      restaged(prepared.session(), change.all(later), "first restage");
      Base base;
      restaged(prepared.session(),
               {Epoch{kEpoch + 500000}, {}, base.targets(), std::nullopt},
               "second restage");
      Overrides edits = with(identity_overrides(1, 0, kEpoch + 500000), change.overrides());
      edits.push_back({"models.scene.params.trajectory", trajectory_yaml(base.targets())});
      same_dwell(prepared.run(), run_reference(edits, 64, 1, 256).front(), "two restages in a row");
    }
    std::printf("two restages: the second counts\n");

    // Without a start the epoch stays.
    {
      Prepared prepared;
      restaged(prepared.session(), change.all(std::nullopt), "restage without a start");
      same_dwell(prepared.run(),
                 run_reference(change.overrides(), 64, 1, 256).front(),
                 "restage without a start");
    }
    std::printf("restage without a start: the configured epoch\n");
  }

  void refusals() {
    const Change change;
    const Epoch later{kEpoch + 1234567};
    const std::vector<Dwell> plain = run_reference({}, 64, 1, 256, {Rearm{}});
    constexpr const char* kPushed = "restage needs the configured collection with no block pushed";

    // Before prepare and after close.
    {
      ComposerOptions options;
      options.builtins = builtins;
      Session session(options);
      UpdateArrays arrays;
      refused(session.restage(update_of(change.all(later), arrays)),
              StatusCode::invalid_argument,
              "restage needs a prepared, open Session",
              "before configure");
    }
    {
      Prepared prepared;
      require(is_ok(prepared.session().close()), "close");
      UpdateArrays arrays;
      refused(prepared.session().restage(update_of(change.all(later), arrays)),
              StatusCode::invalid_argument,
              "restage needs a prepared, open Session",
              "after close");
    }

    // A pushed block: mid-dwell (the first of four 16-pulse blocks pushed) and after the whole
    // dwell.
    {
      Prepared prepared({{"execution.memory_plan.pulses_per_block", "16"}});
      Session& session = prepared.session();
      const std::size_t blocks = session.block_count();
      require(blocks > 1, "the dwell has one block");
      BlockHeader header{};
      require(is_ok(session.block_at(0, header)), "block 0");
      require(session.push(header).state != StepState::failed, "push block 0");
      UpdateArrays arrays;
      refused(session.restage(update_of(change.all(later), arrays)),
              StatusCode::invalid_argument,
              kPushed,
              "after one block was pushed");
    }
    {
      Prepared prepared;
      same_dwell(prepared.run(), plain[0], "the configured dwell");
      UpdateArrays arrays;
      refused(prepared.session().restage(update_of(change.all(later), arrays)),
              StatusCode::invalid_argument,
              kPushed,
              "after the dwell ran");
      rearmed(prepared.session(), {}, "re-arm after the refused restage");
      Dwell next = prepared.run();
      same_dwell(next, plain[1], "the re-arm after a refused restage");

      // After a re-arm, before any block of the new dwell was pushed.
      UpdateArrays again;
      refused(prepared.session().restage(update_of(change.all(std::nullopt), again)),
              StatusCode::invalid_argument,
              kPushed,
              "after a re-arm");
    }
    {
      Prepared prepared;
      rearmed(prepared.session(), {}, "re-arm before the first dwell ran");
      UpdateArrays arrays;
      refused(prepared.session().restage(update_of(change.all(std::nullopt), arrays)),
              StatusCode::invalid_argument,
              kPushed,
              "after a re-arm of an unrun dwell");
      same_dwell(prepared.run(), plain[1], "the re-armed dwell after a refused restage");
    }

    // An unknown model, then wrong chips with every other part valid: nothing changes.
    {
      Prepared prepared;
      UpdateArrays arrays;
      DwellUpdate update = update_of(change.all(later), arrays);
      if (arrays.targets) arrays.targets->scene = {"nothing", 7};
      refused(prepared.session().restage(update),
              StatusCode::invalid_argument,
              "re-arm targets name no model 'nothing'",
              "targets for an unknown model");
      Rearm wrong = change.all(later);
      wrong.chips.pop_back();
      UpdateArrays short_code;
      refused(prepared.session().restage(update_of(wrong, short_code)),
              StatusCode::invalid_argument,
              "waveform: replacement chips differ from the configured chip count",
              "valid targets, knots and start with twelve chips");
      same_dwell(prepared.run(), plain[0], "the configured dwell after refused restages");
      rearmed(prepared.session(), {}, "re-arm after refused restages");
      same_dwell(prepared.run(), plain[1], "the next dwell after refused restages");
    }

    // A refusal after the timeline has staged the restage: block epochs that would leave the
    // Epoch range. The block starts 1 ns after the collection epoch, so a restage at the
    // largest Epoch passes the timeline (which takes any start for the configured dwell) and
    // every component's check, then moves the block past the range. The targets, knots and
    // chips it carries were checked too, and none of them may apply: the configured dwell and
    // its re-arm equal, byte for byte, those of a Session without the refused call.
    {
      const Overrides shifted{{"execution.blocks.0.epoch_gps_ns", std::to_string(kEpoch + 1)}};
      const std::vector<Dwell> unrefused = run_reference(shifted, 64, 1, 256, {Rearm{}});
      Prepared prepared(shifted);
      UpdateArrays arrays;
      refused(prepared.session().restage(
                  update_of(change.all(Epoch{std::numeric_limits<std::int64_t>::max()}), arrays)),
              StatusCode::invalid_argument,
              "re-arm block epochs exceed the Epoch range",
              "a restage whose block epochs leave the Epoch range");
      BlockHeader header{};
      require(is_ok(prepared.session().block_at(0, header)) && header.epoch.gps_ns == kEpoch + 1,
              "the refused restage moved the block epoch");
      same_dwell(prepared.run(), unrefused[0], "the configured dwell after a late refusal");
      rearmed(prepared.session(), {}, "re-arm after a late refusal");
      same_dwell(prepared.run(), unrefused[1], "the next dwell after a late refusal");
      // The refused restage's parts would have changed the dwell.
      require(unrefused[0].iq !=
                  run_reference(with(shifted, change.overrides()), 64, 1, 256).front().iq,
              "the restage's parts change nothing");
    }

    // A component without ICollectionStart: a receive effect (test.receiver.fixed).
    {
      Prepared prepared({{"models.fixed", "{type: test.receiver.fixed, params: {}}"},
                         {"stages.receive.models.effects", "[receiver_noise, fixed]"}});
      UpdateArrays arrays;
      refused(prepared.session().restage(update_of(change.all(later), arrays)),
              StatusCode::not_supported,
              "fixed does not support re-arm",
              "a receive effect without ICollectionStart");
    }
  }

  const std::map<std::string, std::function<void()>> kChecks{{"equivalence", equivalence},
                                                             {"refusals", refusals}};
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 || !kChecks.count(argv[1])) {
    std::fprintf(stderr, "usage: %s CHECK\n", argv[0]);
    return 2;
  }
  try {
    kChecks.at(argv[1])();
    std::printf("session.restage.%s: PASS\n", argv[1]);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "session.restage.%s: FAIL: %s\n", argv[1], error.what());
    return 1;
  }
}
