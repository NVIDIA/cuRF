// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Session::rearm and Session::restage with parameter entries (DwellUpdate::params,
 * IParamUpdate): new parameters for prepared models, applied in place.
 *
 * The pipeline is tests/simulator/reference_pd.yaml with analytic Gaussian antennas, an
 * authored receive reference H and a receiver gain after the thermal noise, run through
 * Session::configure_yaml with the simulation types registered as built-ins. The helpers of
 * tests/simulator/support.hpp run the dwells and compare them byte for byte (samples, pulse
 * times, noise power and dwell start).
 *
 * Each check is one CTest (session.params.<check>), selected by its name on the command line:
 * - applied: a re-arm, and a restage, carrying a steered mounting (in azimuth and elevation,
 *   which tilts the patterns) for both antennas and a new gain give the dwell of a pipeline
 *   configured with those parameters (re-armed alike), byte for byte, noise power included;
 *   the entries change the dwell; a later re-arm without entries keeps them; a mounting alone
 *   and a gain alone each give their configured pipeline's dwell.
 * - refusals: an unknown model, a model without replaceable parameters, a model named twice,
 *   a change the model cannot make in place (another beamwidth), a value the gain's schema
 *   refuses, and valid entries in a restage that is refused after the models took them (block
 *   epochs beyond the Epoch range), each refused with its code and message; the dwells after
 *   them equal the dwells without the refused calls, so the check phase changed nothing. With
 *   a second receive stage that consumes the first one's signal, a new gain (which changes
 *   the noise power that stage was composed with) is refused with not_supported, and a new
 *   mounting, which changes no description, is applied.
 * - timeline: a re-arm and a restage with a timeline entry carrying a new carrier, peak power
 *   and transmit loss equal a pipeline configured with them (block headers included); the
 *   entry's identity (collection ID, epoch, transmission_id_offset) is ignored; each value
 *   alone equals its configured pipeline.
 * - timeline_refusals: timeline entries changing the sample count, history pulses or the
 *   domain are refused with not_supported, a negative carrier with invalid_argument; nothing
 *   changed. (The PRF, pulse count, transmission IDs, jitter and range gate start are applied
 *   in place: tests/session/timing.cpp.)
 * - restores: a re-arm refused after the models took its parameters (block epochs beyond the
 *   Epoch range), twice in a row, restores the parameters of the last accepted re-arm, for
 *   the antennas and gain and for the timeline; antenna fields other than the mounting
 *   (power_gain, a polarization, a table's outside field, a grid value, node counts for an
 *   inline grid) are refused and a table antenna is steered in place; an ADC whose step
 *   follows the noise refuses a gain and the next re-arm runs as before (receiver hardware
 *   effects only); a gain re-armed with CUDA graphs equals a configured pipeline.
 * - phase_error: a receiver phase error (polynomial, polynomial with jitter, a table on
 *   custom unsorted IDs) re-armed twice equals pipelines configured for dwells 1 and 2 with
 *   the effect's IDs moved by k max(T), and restaged at a later epoch equals the configured
 *   dwell there.
 * - described_once: an effect that refuses a second describe() (registered by the test) after
 *   the gain: re-arms without parameters and with antenna parameters run as before; a new
 *   gain is refused and the next re-arm still runs; before the gain, a new gain is applied.
 *   An effect whose second describe() faults fails the re-arm with the fault's code.
 * - unmarked_model: an effect without IParamUpdateModel (registered by the test): a re-arm
 *   without parameters runs as before; a re-arm and a restage with a parameter entry are
 *   refused with not_supported, naming the model, with nothing changed.
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <curf/simulator/config/tree.hpp>
#include <functional>
#include <limits>
#include <map>

#include "support.hpp"
#include "test_effects.hpp"

namespace {
  using namespace simtest;

  constexpr std::int64_t kDwellNs = 6400000;  // 64 pulses at 10 kHz
  using Quat = std::array<double, 4>;

  const std::string kPattern =
      "family: gaussian, az_beamwidth_rad: 0.6, el_beamwidth_rad: 0.8, power_gain: 1000.0";

  std::string quaternion_text(const Quat& q) {
    return "[" + real(q[0]) + ", " + real(q[1]) + ", " + real(q[2]) + ", " + real(q[3]) + "]";
  }

  // The pattern turned 0.2 rad in azimuth and 0.05 rad in elevation: R_z(az) R_y(-el).
  Quat steered() {
    const double a = 0.1, e = 0.025;
    const Quat az{std::cos(a), 0, 0, std::sin(a)}, el{std::cos(e), 0, -std::sin(e), 0};
    return {az[0] * el[0] - az[3] * el[3],
            az[0] * el[1] + az[1] * el[0] + az[2] * el[3] - az[3] * el[2],
            az[0] * el[2] - az[1] * el[3] + az[2] * el[0] + az[3] * el[1],
            az[0] * el[3] + az[1] * el[2] - az[2] * el[1] + az[3] * el[0]};
  }

  // The pipeline's antennas (with `mounting`, when given) and receiver gain.
  Overrides pipeline(const std::optional<Quat>& mounting, double gain) {
    const std::string antenna =
        "{type: curf.simulation.antenna.analytic, params: {" + kPattern +
        (mounting ? ", pattern_to_body: " + quaternion_text(*mounting) : std::string()) + "}}";
    return {{"models.tx_antenna", antenna},
            {"models.rx_antenna", antenna},
            {"models.timeline.params.nominal_rx_jones", "[[1.0, 0.0], [0.0, 0.0]]"},
            {"models.receiver_gain",
             "{type: curf.simulation.receiver.gain, params: {gain: " + real(gain) + "}}"},
            {"stages.receive.models.effects", "[receiver_noise, receiver_gain]"}};
  }

  Overrides with(Overrides edits, const Overrides& more) {
    edits.insert(edits.end(), more.begin(), more.end());
    return edits;
  }

  // Parameter trees and the entries that name them; `entries` views the trees.
  struct Entries {
    std::vector<ParamTree> trees;
    std::vector<DwellParams> entries;
    std::vector<std::string> names;
    Entries() = default;
    Entries(const Entries&) = delete;
    Entries& operator=(const Entries&) = delete;

    Entries& add(const std::string& model, ParamTree tree) {
      names.push_back(model);
      trees.push_back(std::move(tree));
      return *this;
    }
    // The antennas' parameters with `mounting` (and another beamwidth when `width` is given).
    Entries& antennas(const Quat& mounting, double width = 0.6) {
      for (const char* model : {"tx_antenna", "rx_antenna"}) {
        ParamTree tree = ParamTree::object();
        tree.set("family", "gaussian");
        tree.set("az_beamwidth_rad", width);
        tree.set("el_beamwidth_rad", 0.8);
        tree.set("power_gain", 1000.0);
        tree.set("pattern_to_body",
                 ParamTree::list({mounting[0], mounting[1], mounting[2], mounting[3]}));
        add(model, std::move(tree));
      }
      return *this;
    }
    Entries& gain(double value, const std::string& model = "receiver_gain") {
      ParamTree tree = ParamTree::object();
      tree.set("gain", value);
      return add(model, std::move(tree));
    }
    // The update with these entries (views taken once every tree is in place).
    DwellUpdate update(std::optional<Epoch> start = std::nullopt) {
      entries.clear();
      for (std::size_t i = 0; i < trees.size(); ++i)
        entries.push_back({{names[i].data(), names[i].size()}, trees[i].view()});
      DwellUpdate value;
      value.start = start;
      value.params = entries;
      return value;
    }
  };

  // One configured and prepared Session of reference_pd.yaml with `overrides` (and `text` in
  // place of reference_pd.yaml when given) and its run context; `run` runs the dwell its
  // blocks describe.
  class Prepared {
   public:
    explicit Prepared(const Overrides& overrides,
                      const std::string& text = reference_yaml(),
                      curf_register_function types = builtins) {
      ComposerOptions options;
      options.builtins = types;
      session_ = std::make_unique<Session>(options);
      std::vector<CompositionOverride> edits;
      for (const auto& [path, value] : overrides)
        edits.push_back({{path.data(), path.size()}, {value.data(), value.size()}});
      config::Error error{};
      require(is_ok(session_->configure_yaml({text.data(), text.size()},
                                             edits.data(),
                                             edits.size(),
                                             error)),
              std::string("configure: ") + error.path + ": " + error.message);
      const std::string context_text = context_yaml();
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
    Stream stream_;
    RunContextOwner context_;
    std::unique_ptr<Session> session_;
  };

  void accepted(Status status, const std::string& label) {
    require(is_ok(status), label + ": " + (status.message ? status.message : ""));
  }

  // `status` is a refusal with `code` whose message contains `text`.
  void refused(Status status, StatusCode code, const std::string& text, const std::string& label) {
    const std::string message = status.message ? status.message : "";
    require(status.code == code && message.find(text) != std::string::npos,
            label + ": expected a refusal containing \"" + text + "\", got \"" + message + "\"");
    std::printf("%s: refused (%s)\n", label.c_str(), message.c_str());
  }

  void applied() {
    const Overrides plain = pipeline(std::nullopt, 2.0);
    const Overrides changed = pipeline(steered(), 3.0);
    // Re-armed: dwell 1 of a pipeline configured with the new parameters, and dwell 2 (a
    // re-arm without entries) keeps them.
    std::vector<Dwell> dwells;
    {
      Prepared prepared(plain);
      dwells.push_back(prepared.run());
      Entries entries;
      entries.antennas(steered()).gain(3.0);
      accepted(prepared.session().rearm(entries.update()), "re-arm with parameters");
      dwells.push_back(prepared.run());
      accepted(prepared.session().rearm({}), "re-arm without parameters");
      dwells.push_back(prepared.run());
    }
    const std::vector<Dwell> configured = run_reference(changed, 64, 1, 256, {Rearm{}, Rearm{}});
    const std::vector<Dwell> unchanged = run_reference(plain, 64, 1, 256, {Rearm{}});
    same(dwells[0], unchanged[0], "the configured dwell");
    same(dwells[1], configured[1], "re-armed with parameters against a configured pipeline");
    same(dwells[2], configured[2], "the next re-arm keeps the parameters");
    require(dwells[1].iq != unchanged[1].iq, "the parameters changed nothing");
    require(dwells[1].noise_power != unchanged[1].noise_power,
            "the gain left the noise power unchanged");
    signal_present(dwells[1], "re-armed with parameters");
    std::printf("re-arm with a steered mounting and a gain: equal to a configured pipeline\n");

    // Restaged: the configured dwell of a pipeline configured with them.
    {
      Prepared prepared(plain);
      Entries entries;
      entries.antennas(steered()).gain(3.0);
      accepted(prepared.session().restage(entries.update()), "restage with parameters");
      same(prepared.run(), configured[0], "restaged with parameters against a configured one");
    }
    std::printf("restage with a steered mounting and a gain: equal to a configured pipeline\n");

    // Each alone.
    {
      Prepared prepared(plain);
      prepared.run();
      Entries mounting;
      mounting.antennas(steered());
      accepted(prepared.session().rearm(mounting.update()), "re-arm with a mounting");
      same(prepared.run(),
           run_reference(pipeline(steered(), 2.0), 64, 1, 256, {Rearm{}})[1],
           "a mounting alone");
      Entries gain;
      gain.gain(0.5);
      accepted(prepared.session().rearm(gain.update()), "re-arm with a gain");
      same(prepared.run(),
           run_reference(pipeline(steered(), 0.5), 64, 1, 256, {Rearm{}, Rearm{}})[2],
           "a gain alone");
    }
    std::printf("a mounting alone and a gain alone: equal to configured pipelines\n");
  }

  void refusals() {
    const Overrides plain = pipeline(std::nullopt, 2.0);
    const std::vector<Dwell> unchanged = run_reference(plain, 64, 1, 256, {Rearm{}});
    {
      Prepared prepared(plain);
      Session& session = prepared.session();
      Entries unknown;
      unknown.gain(3.0, "nothing");
      refused(session.restage(unknown.update()),
              StatusCode::invalid_argument,
              "re-arm params name no model 'nothing'",
              "restage naming an unknown model");
      same(prepared.run(), unchanged[0], "the configured dwell after a refused restage");

      Entries foreign;
      foreign.gain(3.0, "receiver_noise");
      refused(session.rearm(foreign.update()),
              StatusCode::invalid_argument,
              "receiver_noise: re-arm params need a model with replaceable parameters",
              "a model without replaceable parameters");
      Entries twice;
      twice.gain(3.0).gain(4.0);
      refused(session.rearm(twice.update()),
              StatusCode::invalid_argument,
              "receiver_gain: re-arm params repeat this model",
              "a model named twice");
      Entries width;
      width.antennas(steered(), 0.5).gain(3.0);
      refused(session.rearm(width.update()),
              StatusCode::not_supported,
              "tx_antenna: antenna parameters other than pattern_to_body change by a rebuild",
              "another beamwidth");
      Entries negative;
      negative.antennas(steered()).gain(-1.0);
      refused(session.rearm(negative.update()),
              StatusCode::invalid_argument,
              "receiver_gain: ",
              "a negative gain");
      Entries unknown_key;
      unknown_key.add("receiver_gain", ParamTree::object().set("gain", 3.0).set("loss", 1.0));
      refused(session.rearm(unknown_key.update()),
              StatusCode::invalid_argument,
              "receiver_gain: re-arm params",
              "an unknown parameter");
      accepted(session.rearm({}), "re-arm after the refusals");
      same(prepared.run(), unchanged[1], "the next dwell after refused re-arms");
    }
    std::printf("refused entries change nothing\n");

    // Refused after the models took the new parameters for the remaining checks: the block
    // epochs leave the Epoch range. The models must be restored, so the configured dwell and
    // its re-arm equal those of a Session without the refused call.
    {
      const Overrides shifted =
          with(plain, {{"execution.blocks.0.epoch_gps_ns", std::to_string(kEpoch + 1)}});
      const std::vector<Dwell> unrefused = run_reference(shifted, 64, 1, 256, {Rearm{}});
      Prepared prepared(shifted);
      Entries entries;
      entries.antennas(steered()).gain(3.0);
      refused(prepared.session().restage(
                  entries.update(Epoch{std::numeric_limits<std::int64_t>::max()})),
              StatusCode::invalid_argument,
              "re-arm block epochs exceed the Epoch range",
              "valid parameters in a restage refused after the checks");
      same(prepared.run(), unrefused[0], "the configured dwell after a late refusal");
      accepted(prepared.session().rearm({}), "re-arm after a late refusal");
      same(prepared.run(), unrefused[1], "the next dwell after a late refusal");
      require(
          unrefused[1].iq !=
              run_reference(with(shifted, pipeline(steered(), 3.0)), 64, 1, 256, {Rearm{}})[1].iq,
          "the refused parameters change nothing");
    }
    std::printf("a refusal after the models took the parameters restores them\n");

    // A second receive stage consumes the first one's signal and keeps its description.
    {
      Overrides chained =
          with(plain,
               {{"stages.receive2",
                 "{type: curf.simulation.stage.receive, models: {effects: []}, params: {}}"},
                {"flows",
                 "[[schedule.pulse, scatter.pulse], [schedule.pulse, synthesize.pulse], "
                 "[scatter.carrier, synthesize.carrier], [schedule.pulse, receive.pulse], "
                 "[synthesize.signal, receive.signal], [schedule.pulse, receive2.pulse], "
                 "[receive.signal, receive2.signal]]"}});
      Prepared prepared(chained);
      Session& session = prepared.session();
      const Dwell first = prepared.run();
      Entries gain;
      gain.gain(3.0);
      refused(session.rearm(gain.update()),
              StatusCode::not_supported,
              "receive: re-arm would change the signal description that receive2 consumes",
              "a gain that changes a consumed description");
      Entries mounting;
      mounting.antennas(steered());
      accepted(session.rearm(mounting.update()), "a mounting with a consumed description");
      const Dwell second = prepared.run();
      same(first, unchanged[0], "the chained pipeline's first dwell");
      same(second,
           run_reference(pipeline(steered(), 2.0), 64, 1, 256, {Rearm{}})[1],
           "the chained pipeline after a mounting");
    }
    std::printf("a consumed description that would change is refused\n");
  }

  // The block headers of two dwells, byte for byte.
  void same_headers(const Dwell& a, const Dwell& b, const std::string& label) {
    require(a.headers.size() == b.headers.size() &&
                std::memcmp(a.headers.data(),
                            b.headers.data(),
                            a.headers.size() * sizeof(BlockHeader)) == 0,
            label + ": block headers differ");
  }

  // The timeline parameters of reference_pd.yaml with `carrier_hz`, `peak_power_w` and
  // `tx_loss`, edited by `edit`.
  ParamTree timeline_params(double carrier_hz,
                            double peak_power_w,
                            double tx_loss,
                            const std::function<void(ParamTree&)>& edit = {}) {
    ParamTree timing = ParamTree::object();
    timing.set("mode", "fixed_prf");
    timing.set("pulse_count", std::int64_t{64});
    timing.set("start_time_s", 0.0);
    timing.set("prf_hz", 10000.0);
    timing.set("first_transmission_id", std::int64_t{1});
    ParamTree tree = ParamTree::object();
    tree.set("domain", "fast_time");
    tree.set("collection_id", std::int64_t{1});
    tree.set("first_window", std::int64_t{0});
    tree.set("epoch_gps_ns", kEpoch);
    tree.set("carrier_hz", carrier_hz);
    tree.set("peak_power_w", peak_power_w);
    tree.set("tx_loss", tx_loss);
    tree.set("sample_count", std::int64_t{256});
    tree.set("axis0", 2.0e-6);
    tree.set("axis_step", 5.0e-8);
    tree.set("receiver_id", std::int64_t{7});
    tree.set("transmitter_id", std::int64_t{7});
    tree.set("tx_phase_ref_id", std::int64_t{1});
    tree.set("rx_phase_ref_id", std::int64_t{1});
    tree.set("timing", std::move(timing));
    if (edit) edit(tree);
    return tree;
  }

  // reference_pd.yaml configured with another carrier, peak power and transmit loss.
  Overrides transmit(double carrier_hz, double peak_power_w, double tx_loss) {
    return {{"models.timeline.params.carrier_hz", real(carrier_hz)},
            {"models.timeline.params.peak_power_w", real(peak_power_w)},
            {"models.timeline.params.tx_loss", real(tx_loss)}};
  }

  // A timeline entry with a new carrier, peak power and transmit loss, in a re-arm and in a
  // restage, against pipelines configured with them (block headers included); the entry's
  // identity fields are ignored; a carrier alone changes the dwell.
  void timeline() {
    const std::vector<Dwell> configured =
        run_reference(transmit(9.6e9, 150.0, 1.5), 64, 1, 256, {Rearm{}, Rearm{}});
    const std::vector<Dwell> unchanged = run_reference({}, 64, 1, 256, {Rearm{}});
    {
      Prepared prepared({});
      same(prepared.run(), unchanged[0], "the configured dwell");
      Entries entries;
      entries.add("timeline", timeline_params(9.6e9, 150.0, 1.5));
      accepted(prepared.session().rearm(entries.update()), "re-arm with timeline parameters");
      const Dwell first = prepared.run();
      same(first, configured[1], "re-armed with a carrier, power and loss");
      same_headers(first, configured[1], "re-armed with a carrier, power and loss");
      require(first.iq != unchanged[1].iq, "the timeline parameters changed nothing");
      signal_present(first, "re-armed with a carrier, power and loss");
      // Another collection identity in the entry: ignored, the re-arm sets the identity. The
      // offset alone would make the entry's IDs overflow.
      Entries identity;
      identity.add("timeline", timeline_params(9.6e9, 150.0, 1.5, [](ParamTree& tree) {
                     tree.set("collection_id", std::int64_t{9});
                     tree.set("epoch_gps_ns", kEpoch + 12345);
                     tree.set("transmission_id_offset", std::numeric_limits<std::int64_t>::max());
                   }));
      accepted(prepared.session().rearm(identity.update()), "re-arm with another identity");
      const Dwell second = prepared.run();
      same(second, configured[2], "an entry with another identity");
      same_headers(second, configured[2], "an entry with another identity");
    }
    std::printf("re-arm with a carrier, power and loss: equal to a configured pipeline\n");
    {
      Prepared prepared({});
      Entries entries;
      entries.add("timeline", timeline_params(9.6e9, 150.0, 1.5));
      accepted(prepared.session().restage(entries.update()), "restage with timeline parameters");
      const Dwell restaged = prepared.run();
      same(restaged, configured[0], "restaged with a carrier, power and loss");
      same_headers(restaged, configured[0], "restaged with a carrier, power and loss");
      accepted(prepared.session().rearm({}), "re-arm after the restage");
      same(prepared.run(), configured[1], "the re-arm after the restage keeps them");
    }
    std::printf("restage with a carrier, power and loss: equal to a configured pipeline\n");
    // Each alone, in a row.
    {
      Prepared prepared({});
      prepared.run();
      const std::vector<std::pair<std::string, ParamTree>> steps{
          {"a carrier", timeline_params(9.6e9, 100.0, 1.0)},
          {"a peak power", timeline_params(9.6e9, 150.0, 1.0)},
          {"a transmit loss", timeline_params(9.6e9, 150.0, 1.5)}};
      const std::vector<Overrides> references{transmit(9.6e9, 100.0, 1.0),
                                              transmit(9.6e9, 150.0, 1.0),
                                              transmit(9.6e9, 150.0, 1.5)};
      std::vector<Rearm> rearms;
      for (std::size_t k = 0; k < steps.size(); ++k) {
        Entries entries;
        entries.add("timeline", steps[k].second);
        accepted(prepared.session().rearm(entries.update()), steps[k].first);
        rearms.push_back({});
        same(prepared.run(),
             run_reference(references[k], 64, 1, 256, rearms)[k + 1],
             steps[k].first + " alone");
      }
    }
    std::printf("a carrier, a peak power and a transmit loss alone: equal to configured ones\n");
  }

  // Timeline entries that change what stays fixed (the sample count, history pulses, the
  // domain) are refused and change nothing; a value construction refuses is refused with
  // invalid_argument.
  void timeline_refusals() {
    const std::vector<Dwell> unchanged = run_reference({}, 64, 1, 256, {Rearm{}});
    Prepared prepared({});
    same(prepared.run(), unchanged[0], "the configured dwell");
    const std::vector<std::pair<std::string, std::function<void(ParamTree&)>>> changes{
        {"a sample count", [](ParamTree& tree) { tree.set("sample_count", std::int64_t{128}); }},
        {"history pulses",
         [](ParamTree& tree) {
           tree.find("timing")->set("fill_count", std::int64_t{1});
           tree.find("timing")->set("lookback_s", 1.5e-4);
         }},
        {"the domain", [](ParamTree& tree) {
           tree.set("domain", "fd_stepped");
           tree.set("axis0", 9.4e9);
           tree.set("axis_step", 1.0e6);
           tree.set("srp_scene_m", ParamTree::list({ParamTree::list({0.0, 0.0, 0.0})}));
           tree.set("sar_afdop", ParamTree::list({0.0}));
           tree.set("sar_toa1_s", ParamTree::list({0.0}));
           tree.set("sar_toa2_s", ParamTree::list({1.0e-6}));
         }}};
    for (const auto& [label, edit] : changes) {
      Entries entries;
      entries.add("timeline", timeline_params(9.6e9, 150.0, 1.5, edit));
      refused(prepared.session().rearm(entries.update()),
              StatusCode::not_supported,
              "timeline: timeline parameters other than carrier_hz, peak_power_w, tx_loss, "
              "axis0 and the pulse timing of generated timing without fill pulses or look-back "
              "change by a rebuild",
              "a timeline entry with " + label);
    }
    Entries negative;
    negative.add("timeline", timeline_params(-1.0, 150.0, 1.5));
    const Status status = prepared.session().rearm(negative.update());
    require(status.code == StatusCode::invalid_argument,
            std::string("a negative carrier was not refused with invalid_argument: ") +
                (status.message ? status.message : ""));
    std::printf("a negative carrier: refused (%s)\n", status.message ? status.message : "");
    accepted(prepared.session().rearm({}), "re-arm after the refusals");
    same(prepared.run(), unchanged[1], "the next dwell after refused timeline entries");
    std::printf("refused timeline entries change nothing\n");
  }

  // A start whose block epochs leave the Epoch range, for pipelines whose block epoch is one
  // nanosecond after the timeline's (kShifted): refused after the models took the update's
  // parameters.
  constexpr Epoch kTooLate{std::numeric_limits<std::int64_t>::max()};
  const Overrides kShifted{{"execution.blocks.0.epoch_gps_ns", std::to_string(kEpoch + 1)}};

  // A refusal after the models took new parameters restores the parameters they had, which a
  // previous re-arm may have replaced: mountings, gains and timeline values. Two late
  // refusals in a row; a gain an ADC (whose step follows the noise) refuses; antenna fields
  // other than the mounting; a parameter re-arm with CUDA graphs.
  void restores() {
    const Overrides plain = pipeline(std::nullopt, 2.0);
    const Quat other{std::cos(0.2), 0.0, 0.0, std::sin(0.2)};
    {
      Prepared prepared(with(plain, kShifted));
      prepared.run();
      Entries first;
      first.antennas(steered()).gain(3.0);
      accepted(prepared.session().rearm(first.update()), "re-arm with mounting A and gain 3");
      prepared.run();
      Entries second;
      second.antennas(other).gain(0.5);
      refused(prepared.session().rearm(second.update(kTooLate)),
              StatusCode::invalid_argument,
              "re-arm block epochs exceed the Epoch range",
              "mounting B refused late");
      Entries third;
      third.gain(4.0);
      refused(prepared.session().rearm(third.update(kTooLate)),
              StatusCode::invalid_argument,
              "re-arm block epochs exceed the Epoch range",
              "a second late refusal in a row");
      accepted(prepared.session().rearm({}), "re-arm without entries");
      same(prepared.run(),
           run_reference(with(pipeline(steered(), 3.0), kShifted),
                         64,
                         1,
                         256,
                         {Rearm{}, Rearm{}})[2],
           "after late refusals: the parameters of the last accepted re-arm");
    }
    std::printf("late refusals restore the parameters of the last accepted re-arm\n");
    {
      Prepared prepared(kShifted);
      prepared.run();
      Entries first;
      first.add("timeline", timeline_params(9.6e9, 150.0, 1.5));
      accepted(prepared.session().rearm(first.update()), "re-arm with carrier A");
      prepared.run();
      Entries second;
      second.add("timeline", timeline_params(9.7e9, 50.0, 2.0));
      refused(prepared.session().rearm(second.update(kTooLate)),
              StatusCode::invalid_argument,
              "re-arm block epochs exceed the Epoch range",
              "carrier B refused late");
      accepted(prepared.session().rearm({}), "re-arm without entries");
      same(prepared.run(),
           run_reference(with(transmit(9.6e9, 150.0, 1.5), kShifted),
                         64,
                         1,
                         256,
                         {Rearm{}, Rearm{}})[2],
           "after a late refusal: the carrier of the last accepted re-arm");
    }
    std::printf("a late refusal restores the timeline values of the last accepted re-arm\n");

    // Antenna fields other than the mounting: power_gain, a polarization, a table's outside
    // field, node counts and a grid value.
    {
      Prepared prepared(plain);
      Entries gain;
      for (const char* model : {"tx_antenna", "rx_antenna"}) {
        ParamTree tree = ParamTree::object();
        tree.set("family", "gaussian");
        tree.set("az_beamwidth_rad", 0.6);
        tree.set("el_beamwidth_rad", 0.8);
        tree.set("power_gain", 900.0);
        gain.add(model, std::move(tree));
      }
      refused(prepared.session().restage(gain.update()),
              StatusCode::not_supported,
              "tx_antenna: antenna parameters other than pattern_to_body change by a rebuild",
              "another antenna power_gain");
    }
    {
      const std::string polarized =
          "{type: curf.simulation.antenna.polarized, params: {family: gaussian, "
          "az_beamwidth_rad: 0.6, el_beamwidth_rad: 0.8, power_gain: 1000.0, polarization: "
          "{kind: H}}}";
      Prepared prepared(with(plain, {{"models.rx_antenna", polarized}}));
      Entries entries;
      ParamTree tree = ParamTree::object();
      tree.set("family", "gaussian");
      tree.set("az_beamwidth_rad", 0.6);
      tree.set("el_beamwidth_rad", 0.8);
      tree.set("power_gain", 1000.0);
      tree.set("polarization", ParamTree::object().set("kind", "V"));
      entries.add("rx_antenna", std::move(tree));
      refused(prepared.session().restage(entries.update()),
              StatusCode::not_supported,
              "rx_antenna: antenna parameters other than pattern_to_body change by a rebuild",
              "another polarization");
    }
    {
      const auto table = [](double outside, double node, const std::optional<Quat>& mounting) {
        ParamTree tree = ParamTree::object();
        tree.set("coordinate_system", "az_el");
        tree.set("field_unit", "sqrt_gain");
        tree.set("reference_frequency_hz", 9.5e9);
        tree.set("azimuth_rad", ParamTree::list({-1.5, 1.5}));
        tree.set("elevation_rad", ParamTree::list({-1.0, 1.0}));
        const ParamTree one = ParamTree::list({node, 0.0}), half = ParamTree::list({20.0, 0.0});
        tree.set("field_h",
                 ParamTree::list({ParamTree::list({one, half}), ParamTree::list({half, half})}));
        const ParamTree zero = ParamTree::list({0.0, 0.0});
        tree.set("field_v",
                 ParamTree::list({ParamTree::list({zero, zero}), ParamTree::list({zero, zero})}));
        tree.set("outside",
                 ParamTree::object()
                     .set("kind", "constant")
                     .set("h", ParamTree::list({outside, 0.0}))
                     .set("v", ParamTree::list({0.0, 0.0})));
        tree.set("phase_center_body_m", ParamTree::list({0.0, 0.0, 0.0}));
        if (mounting)
          tree.set(
              "pattern_to_body",
              ParamTree::list({(*mounting)[0], (*mounting)[1], (*mounting)[2], (*mounting)[3]}));
        return tree;
      };
      const auto yaml = [](const std::optional<Quat>& mounting) {
        return "{type: curf.simulation.antenna.table, params: {coordinate_system: az_el, "
               "field_unit: sqrt_gain, reference_frequency_hz: 9.5e9, azimuth_rad: [-1.5, 1.5], "
               "elevation_rad: [-1.0, 1.0], field_h: [[[30.0, 0.0], [20.0, 0.0]], [[20.0, 0.0], "
               "[20.0, 0.0]]], field_v: [[[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]], "
               "outside: {kind: constant, h: [0.0, 0.0], v: [0.0, 0.0]}, phase_center_body_m: "
               "[0.0, 0.0, 0.0]" +
               (mounting ? ", pattern_to_body: " + quaternion_text(*mounting) : std::string()) +
               "}}";
      };
      const Overrides tabled = with(plain, {{"models.rx_antenna", yaml(std::nullopt)}});
      const Overrides mounted = with(plain, {{"models.rx_antenna", yaml(steered())}});
      const std::vector<Dwell> unrefused = run_reference(tabled, 64, 1, 256, {Rearm{}});
      Prepared prepared(tabled);
      Session& session = prepared.session();
      const std::vector<std::pair<std::string, ParamTree>> changes{
          {"another outside field", table(0.5, 30.0, std::nullopt)},
          {"another grid value", table(0.0, 31.0, std::nullopt)},
          {"node counts for the inline grid", [&] {
             ParamTree tree = table(0.0, 30.0, std::nullopt);
             ParamTree counts = ParamTree::object();
             for (const char* key : {"coordinate_system",
                                     "field_unit",
                                     "reference_frequency_hz",
                                     "outside",
                                     "phase_center_body_m"})
               counts.set(key, *tree.find(key));
             counts.set("azimuth_count", std::int64_t{2});
             counts.set("elevation_count", std::int64_t{2});
             return counts;
           }()}};
      for (const auto& [label, tree] : changes) {
        Entries entries;
        entries.add("rx_antenna", tree);
        refused(session.restage(entries.update()),
                StatusCode::not_supported,
                "rx_antenna: antenna parameters other than pattern_to_body change by a rebuild",
                "a table with " + label);
      }
      same(prepared.run(), unrefused[0], "the table antenna's dwell after the refusals");
      Entries steer;
      steer.add("rx_antenna", table(0.0, 30.0, steered()));
      accepted(session.rearm(steer.update()), "a table antenna's new mounting");
      same(prepared.run(),
           run_reference(mounted, 64, 1, 256, {Rearm{}})[1],
           "a table antenna steered in place");
    }
    std::printf("antenna fields other than the mounting are refused; a table is steered\n");

    // An ADC whose step follows the noise refuses another gain before it; nothing changes.
#if defined(CURF_SIMULATOR_RECEIVER_HW)
    {
      const Overrides adc = with(
          plain,
          {{"models.receiver_adc",
            "{type: curf.receiver_hw.adc, params: {bits: 12, noise_lsb: 2.0}}"},
           {"stages.receive.models.effects", "[receiver_noise, receiver_gain, receiver_adc]"}});
      const std::vector<Dwell> unrefused = run_reference(adc, 64, 1, 256, {Rearm{}});
      Prepared prepared(adc);
      same(prepared.run(), unrefused[0], "the ADC pipeline's first dwell");
      Entries gain;
      gain.gain(3.0);
      refused(prepared.session().rearm(gain.update()),
              StatusCode::not_supported,
              "receive: adc: applied to two streams that resolve different steps",
              "a gain before an ADC whose step follows the noise");
      accepted(prepared.session().rearm({}), "re-arm after the ADC's refusal");
      same(prepared.run(), unrefused[1], "the ADC pipeline after the refused gain");
      std::printf("an ADC whose step follows the noise refuses a gain; nothing changed\n");
    }
#else
    std::printf("SKIPPED (receiver hardware effects not built): the ADC refusal\n");
#endif

    // CUDA graphs on: a gain re-arm equals a pipeline configured with it (graphs on too).
    {
      const Overrides graphs = with(plain, {{"execution.cuda_graphs", "true"}});
      Prepared prepared(graphs);
      prepared.run();
      Entries gain;
      gain.gain(3.0);
      accepted(prepared.session().rearm(gain.update()), "a gain with CUDA graphs");
      same(prepared.run(),
           run_reference(with(graphs, {{"models.receiver_gain.params.gain", "3.0"}}),
                         64,
                         1,
                         256,
                         {Rearm{}})[1],
           "a gain re-armed with CUDA graphs");
    }
    std::printf("a gain re-armed with CUDA graphs: equal to a configured pipeline\n");
  }

  // A receiver phase error in a YAML pipeline, re-armed and restaged: each dwell equals a
  // pipeline configured for it with the effect's IDs moved as the timeline's (dwell k: IDs
  // T + k max(T)), in polynomial mode, with jitter, and in table mode with custom unsorted IDs.
  void phase_error() {
    std::vector<std::int64_t> custom;
    for (std::int64_t i = 0; i < 64; ++i) custom.push_back(2 + (i * 37) % 64 * 3);
    const auto listed = [](const std::vector<std::int64_t>& ids, std::int64_t offset) {
      std::string text = "[";
      for (std::size_t i = 0; i < ids.size(); ++i)
        text += (i ? ", " : "") + std::to_string(ids[i] + offset);
      return text + "]";
    };
    std::vector<double> table;
    table.reserve(64);
    for (int i = 0; i < 64; ++i) table.push_back(0.05 * i - 0.002 * i * i);
    struct Case {
      std::string name;
      bool jitter, custom;
    };
    for (const Case& c : {Case{"polynomial", false, false},
                          Case{"polynomial, jittered", true, false},
                          Case{"table, custom IDs", false, true}}) {
      const std::int64_t step = c.custom ? 191 : 64;
      // The pipeline of dwell k (offset k max(T) in the effect), configured as dwell 0 when
      // `configured` is false.
      const auto phase = [&](std::int64_t offset) {
        Overrides edits;
        const std::string params =
            c.custom ? "{mode: table, transmission_ids: " + listed(custom, offset) +
                           ", phase_rad: " + reals_text(table) + ", source_id: residual}"
                     : "{mode: polynomial, first_transmission_id: " + std::to_string(1 + offset) +
                           ", transmission_count: 64, quadratic_rad: 0.4, cubic_rad: -0.3}";
        edits.emplace_back("models.receiver_phase",
                           "{type: curf.simulation.receiver.phase_error, params: " + params + "}");
        edits.emplace_back("stages.receive.models.effects", "[receiver_noise, receiver_phase]");
        if (c.jitter) {
          edits.emplace_back("models.timeline.params.timing.jitter_bound_s", "2.0e-06");
          edits.emplace_back("models.timeline.params.timing.jitter_seed", "9");
        }
        if (c.custom) {
          edits.emplace_back("models.timeline.params.timing",
                             "{mode: fixed_prf, pulse_count: 64, start_time_s: 0.0, prf_hz: "
                             "10000.0}");
          edits.emplace_back("models.timeline.params.transmission_ids", listed(custom, 0));
        }
        return edits;
      };
      const std::vector<Dwell> rearmed = run_reference(phase(0), 64, 1, 256, {Rearm{}, Rearm{}});
      for (std::int64_t k = 1; k < 3; ++k) {
        const Dwell fresh =
            run_reference(
                with(identity_overrides(1 + k, k * step, kEpoch + k * kDwellNs), phase(k * step)),
                64,
                1,
                256)
                .front();
        same(rearmed[static_cast<std::size_t>(k)],
             fresh,
             c.name + ": dwell " + std::to_string(k) + " against a configured pipeline");
      }
      require(rearmed[1].iq != rearmed[2].iq, c.name + ": dwells 1 and 2 are equal");
      // Restaged at a later epoch: the configured IDs.
      {
        const Epoch later{kEpoch + 1234567};
        Prepared prepared(phase(0));
        DwellUpdate update;
        update.start = later;
        accepted(prepared.session().restage(update), c.name + ": restage");
        same(prepared.run(),
             run_reference(with(identity_overrides(1, 0, later.gps_ns), phase(0)), 64, 1, 256)
                 .front(),
             c.name + ": restaged at a later epoch");
      }
      std::printf("phase error %s: re-armed and restaged dwells equal configured pipelines\n",
                  c.name.c_str());
    }
  }

  // An effect that refuses a second describe() (test.receiver.described_once), as one written
  // to the composition-only describe() contract may: re-arms without parameters never describe
  // it again, nor do parameters of an effect after it; parameters of an effect before it do,
  // and that re-arm is refused with nothing changed.
  void described_once() {
    const Overrides once =
        with(pipeline(std::nullopt, 2.0),
             {{"models.once", "{type: test.receiver.described_once, params: {}}"}});
    const Overrides after_gain =
        with(once, {{"stages.receive.models.effects", "[receiver_noise, receiver_gain, once]"}});
    const Overrides before_gain =
        with(once, {{"stages.receive.models.effects", "[receiver_noise, once, receiver_gain]"}});
    const std::vector<Dwell> plain =
        run_reference(pipeline(std::nullopt, 2.0), 64, 1, 256, {Rearm{}, Rearm{}});
    {
      Prepared prepared(after_gain, reference_yaml(), with_test_effects);
      same(prepared.run(), plain[0], "the configured dwell with the effect");
      accepted(prepared.session().rearm({}), "a re-arm without parameters");
      same(prepared.run(), plain[1], "dwell 1 re-armed without parameters");
      Entries mounting;
      mounting.antennas(steered());
      accepted(prepared.session().rearm(mounting.update()), "a re-arm with antenna parameters");
      same(prepared.run(),
           run_reference(pipeline(steered(), 2.0), 64, 1, 256, {Rearm{}, Rearm{}})[2],
           "dwell 2 re-armed with a mounting");
      Entries gain;
      gain.gain(3.0);
      refused(prepared.session().rearm(gain.update()),
              StatusCode::not_supported,
              "receive: described a second time",
              "a gain before the effect");
      accepted(prepared.session().rearm({}), "a re-arm after the refusal");
    }
    // A describe() that faults (test.receiver.faulted: internal) is no refusal: the re-arm
    // returns the fault's code.
    {
      const Overrides faulted =
          with(pipeline(std::nullopt, 2.0),
               {{"models.faulted", "{type: test.receiver.faulted, params: {}}"},
                {"stages.receive.models.effects", "[receiver_noise, receiver_gain, faulted]"}});
      Prepared prepared(faulted, reference_yaml(), with_test_effects);
      same(prepared.run(), plain[0], "the configured dwell with the faulting effect");
      Entries gain;
      gain.gain(3.0);
      refused(prepared.session().rearm(gain.update()),
              StatusCode::internal,
              "receive: the second describe() faulted",
              "a gain before the faulting effect");
    }
    {
      Prepared prepared(before_gain, reference_yaml(), with_test_effects);
      prepared.run();
      Entries gain;
      gain.gain(3.0);
      accepted(prepared.session().rearm(gain.update()), "a gain after the effect");
      same(prepared.run(),
           run_reference(pipeline(std::nullopt, 3.0), 64, 1, 256, {Rearm{}})[1],
           "a gain after the effect");
    }
    std::printf(
        "an effect described once: re-arms without its chain's parameters describe "
        "nothing\n");
  }

  // A model that follows a collection start but does not declare IParamUpdateModel
  // (test.receiver.unmarked): the Session cannot tell whether it keeps a value derived from
  // another model's parameters, so parameter entries are refused, before any model takes
  // them; re-arms without entries run as before.
  void unmarked_model() {
    const Overrides unmarked =
        with(pipeline(std::nullopt, 2.0),
             {{"models.unmarked", "{type: test.receiver.unmarked, params: {}}"},
              {"stages.receive.models.effects", "[receiver_noise, receiver_gain, unmarked]"}});
    const std::vector<Dwell> plain =
        run_reference(pipeline(std::nullopt, 2.0), 64, 1, 256, {Rearm{}, Rearm{}});
    const char* const text =
        "unmarked: re-arm params need a model that follows parameter replacement";
    {
      Prepared prepared(unmarked, reference_yaml(), with_test_effects);
      Entries gain;
      gain.gain(3.0);
      refused(prepared.session().restage(gain.update()),
              StatusCode::not_supported,
              text,
              "a restage with a gain");
      same(prepared.run(), plain[0], "the configured dwell after the refused restage");
      accepted(prepared.session().rearm({}), "a re-arm without parameters");
      same(prepared.run(), plain[1], "dwell 1 re-armed without parameters");
      refused(prepared.session().rearm(gain.update()),
              StatusCode::not_supported,
              text,
              "a re-arm with a gain");
      Entries mounting;
      mounting.antennas(steered());
      refused(prepared.session().rearm(mounting.update()),
              StatusCode::not_supported,
              text,
              "a re-arm with antenna parameters");
      accepted(prepared.session().rearm({}), "a re-arm after the refusals");
      same(prepared.run(), plain[2], "dwell 2 after the refusals: the gain did not change");
    }
    std::printf("a model without IParamUpdateModel refuses parameter entries only\n");
  }

  const std::map<std::string, std::function<void()>> kChecks{
      {"applied", applied},
      {"refusals", refusals},
      {"timeline", timeline},
      {"timeline_refusals", timeline_refusals},
      {"restores", restores},
      {"phase_error", phase_error},
      {"described_once", described_once},
      {"unmarked_model", unmarked_model}};
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 || !kChecks.count(argv[1])) {
    std::fprintf(stderr, "usage: %s CHECK\n", argv[0]);
    return 2;
  }
  try {
    kChecks.at(argv[1])();
    std::printf("session.params.%s: PASS\n", argv[1]);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "session.params.%s: FAIL: %s\n", argv[1], error.what());
    return 1;
  }
}
