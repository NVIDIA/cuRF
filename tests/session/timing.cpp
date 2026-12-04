// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Session::rearm and Session::restage with timeline entries (DwellUpdate::params) that
 * change the pulse timing, the pulse count, the transmission IDs or the range gate start of a
 * prepared fast-time timeline, against pipelines configured for each dwell.
 *
 * The pipeline is tests/simulator/reference_pd.yaml run through Session::configure_yaml with
 * the simulation types registered as built-ins (tests/simulator/support.hpp). A pipeline
 * configured for dwell k has that dwell's epoch, collection ID 1 + k, timing and base IDs T_k,
 * and transmission_id_offset O_k = max(T_0) + ... + max(T_{k-1}).
 *
 * Each check is one CTest (session.timing.<check>), selected by its name on the command line:
 * - timing: a PRF, a staggered PRI pattern, a jitter bound and seed, a range gate start
 *   (axis0) and all of them together, each in a re-arm (dwells 1 and 2) and in a restage
 *   (dwell 0, then a re-arm), equal a pipeline configured for that dwell byte for byte (IQ,
 *   pulse times, noise power, start), with the same block headers and transmission IDs, and
 *   change the dwell; with a receiver phase error, a PRF change likewise.
 * - count: the pulse count 64, then 48, 96, 160, 64 and 1 at 40 kHz in re-arms, and 32 in a
 *   restage: the blocks of the prepared shape (64 windows) follow the count (one, one, two,
 *   three, one, one block), and each dwell equals a pipeline configured for it byte for byte
 *   (one block of its count), with the headers of one configured with 64-window blocks; a
 *   re-arm without entries keeps the count; the transmission IDs continue without a repeat.
 *   The last refusal check below also runs 128 pulses as two blocks.
 * - shift: listed transmission IDs of other counts and maxima across dwells (64 IDs, 20
 *   unsorted IDs up to 500, 64 again): each dwell equals a pipeline configured with its base
 *   IDs and the running offset, no ID repeats; a receiver phase error refuses a count change
 *   (its table follows the configured IDs) and the next dwell runs as before.
 * - refusals: timeline entries changing the sample count, the sample step, history pulses or
 *   the domain are refused with not_supported; a count change on authored blocks (no memory
 *   plan), one that needs more blocks than the composer allows and one other than a declared
 *   natural_unit_windows are refused with not_supported; each changes nothing (the next dwell
 * equals the unchanged one).
 * - restores: a re-arm with a new count, PRF, jitter and range gate refused after the
 *   timeline took them (block epochs beyond the Epoch range), twice in a row and after an
 *   accepted count change, restores the layout exactly: the next re-arm without entries
 *   equals the run without the refused calls.
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <curf/simulator/config/tree.hpp>
#include <functional>
#include <limits>
#include <map>

#include "support.hpp"

namespace {
  using namespace simtest;

  // The timing of one dwell of reference_pd.yaml: pulse count, fixed PRF or a staggered PRI
  // pattern, jitter, the range gate start and the transmission IDs (listed, or 1 to pulses).
  struct Spec {
    std::int64_t pulses = 64;
    double prf_hz = 10000.0;
    std::vector<double> pattern;
    double jitter_bound_s = 0;
    std::int64_t jitter_seed = 0;
    double axis0 = 2.0e-6;
    std::vector<std::int64_t> ids;

    // The collection length in ns, as the timeline forms its last window edge.
    [[nodiscard]] std::int64_t duration_ns() const {
      double end_s = 0;
      if (pattern.empty()) {
        end_s = static_cast<double>(pulses) * (1 / prf_hz);
      } else {
        for (std::int64_t i = 0; i < pulses; ++i)
          end_s += pattern[static_cast<std::size_t>(i) % pattern.size()];
      }
      return std::llround(end_s * 1e9);
    }
    // max(T): the step of the next dwell's offset.
    [[nodiscard]] std::int64_t step() const {
      std::int64_t largest = ids.empty() ? pulses : 0;
      for (const std::int64_t id : ids) largest = std::max(largest, id);
      return largest;
    }
  };

  std::string ids_text(const std::vector<std::int64_t>& ids, std::int64_t offset = 0) {
    std::string text = "[";
    for (std::size_t i = 0; i < ids.size(); ++i)
      text += (i ? ", " : "") + std::to_string(ids[i] + offset);
    return text + "]";
  }

  // The timeline's timing object of `spec`, as YAML text.
  std::string timing_text(const Spec& spec) {
    std::string text = spec.pattern.empty()
                           ? "{mode: fixed_prf, prf_hz: " + real(spec.prf_hz)
                           : "{mode: staggered_pri, pri_pattern_s: " + reals_text(spec.pattern);
    text += ", pulse_count: " + std::to_string(spec.pulses) + ", start_time_s: 0.0";
    if (spec.jitter_bound_s != 0)
      text += ", jitter_bound_s: " + real(spec.jitter_bound_s) +
              ", jitter_seed: " + std::to_string(spec.jitter_seed);
    if (spec.ids.empty()) text += ", first_transmission_id: 1";
    return text + "}";
  }

  // The timeline entry of `spec`: reference_pd.yaml's timeline parameters with its timing.
  ParamTree timeline_entry(const Spec& spec) {
    ParamTree timing = ParamTree::object();
    if (spec.pattern.empty()) {
      timing.set("mode", "fixed_prf");
      timing.set("prf_hz", spec.prf_hz);
    } else {
      timing.set("mode", "staggered_pri");
      ParamTree pattern = ParamTree::list();
      for (const double pri : spec.pattern) pattern.push(pri);
      timing.set("pri_pattern_s", std::move(pattern));
    }
    timing.set("pulse_count", spec.pulses);
    timing.set("start_time_s", 0.0);
    if (spec.jitter_bound_s != 0) {
      timing.set("jitter_bound_s", spec.jitter_bound_s);
      timing.set("jitter_seed", spec.jitter_seed);
    }
    ParamTree tree = ParamTree::object();
    if (spec.ids.empty()) {
      timing.set("first_transmission_id", std::int64_t{1});
    } else {
      ParamTree ids = ParamTree::list();
      for (const std::int64_t id : spec.ids) ids.push(id);
      tree.set("transmission_ids", std::move(ids));
    }
    tree.set("domain", "fast_time");
    tree.set("collection_id", std::int64_t{1});
    tree.set("first_window", std::int64_t{0});
    tree.set("epoch_gps_ns", kEpoch);
    tree.set("carrier_hz", 9.5e9);
    tree.set("peak_power_w", 100.0);
    tree.set("sample_count", std::int64_t{256});
    tree.set("axis0", spec.axis0);
    tree.set("axis_step", 5.0e-8);
    tree.set("receiver_id", std::int64_t{7});
    tree.set("transmitter_id", std::int64_t{7});
    tree.set("tx_phase_ref_id", std::int64_t{1});
    tree.set("rx_phase_ref_id", std::int64_t{1});
    tree.set("timing", std::move(timing));
    return tree;
  }

  // One authored block of `pulses` windows at `epoch`.
  std::string block_text(std::int64_t pulses, std::int64_t epoch) {
    return "[{block_index: 0, window_begin: 0, window_count: " + std::to_string(pulses) +
           ", epoch_gps_ns: " + std::to_string(epoch) +
           ", scenario_id: 1, receiver_id: 7, presence: 0, scene_version: 1, provenance_hash: "
           "4660}]";
  }

  Overrides with(Overrides edits, const Overrides& more) {
    edits.insert(edits.end(), more.begin(), more.end());
    return edits;
  }

  // reference_pd.yaml configured for one dwell of `spec`: collection `collection`, offset
  // `offset`, at `epoch`; with `per_block`, blocks of that many pulses.
  Overrides configured(const Spec& spec,
                       std::int64_t collection,
                       std::int64_t offset,
                       std::int64_t epoch,
                       std::int64_t per_block = 0) {
    Overrides edits{{"models.timeline.params.timing", timing_text(spec)},
                    {"models.timeline.params.axis0", real(spec.axis0)},
                    {"models.timeline.params.epoch_gps_ns", std::to_string(epoch)},
                    {"models.timeline.params.collection_id", std::to_string(collection)},
                    {"models.timeline.params.transmission_id_offset", std::to_string(offset)},
                    {"execution.blocks", block_text(spec.pulses, epoch)}};
    if (!spec.ids.empty())
      edits.emplace_back("models.timeline.params.transmission_ids", ids_text(spec.ids));
    if (per_block)
      edits.emplace_back("execution.memory_plan.pulses_per_block", std::to_string(per_block));
    return edits;
  }

  // The dwell of a pipeline configured as `edits` (reference_pd.yaml, or `text`).
  Dwell reference(const Overrides& edits,
                  std::int64_t pulses,
                  const std::string& text = reference_yaml()) {
    return run_reference_text(text, edits, pulses, 1, 256).front();
  }

  // One prepared Session of reference_pd.yaml (or `text`) with `overrides`.
  class Prepared {
   public:
    explicit Prepared(const Overrides& overrides,
                      const std::string& text = reference_yaml(),
                      std::size_t maximum_blocks = ComposerOptions{}.maximum_blocks) {
      ComposerOptions options;
      options.builtins = builtins;
      options.maximum_blocks = maximum_blocks;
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
    Dwell run(std::int64_t pulses = 64) {
      Dwell dwell;
      run_reference_dwell(*session_, pulses, 1, 256, 0, dwell);
      return dwell;
    }

   private:
    Stream stream_;
    RunContextOwner context_;
    std::unique_ptr<Session> session_;
  };

  // A DwellUpdate carrying one timeline entry; the entry outlives the call.
  struct Entry {
    ParamTree tree;
    std::string name = "timeline";
    DwellParams params{};
    explicit Entry(ParamTree value) : tree(std::move(value)) {}
    Entry(const Entry&) = delete;
    Entry& operator=(const Entry&) = delete;
    DwellUpdate update(std::optional<Epoch> start = std::nullopt) {
      params = {{name.data(), name.size()}, tree.view()};
      DwellUpdate value;
      value.start = start;
      value.params = {&params, 1};
      return value;
    }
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

  // The block headers of two dwells, byte for byte.
  void same_headers(const Dwell& a, const Dwell& b, const std::string& label) {
    require(a.headers.size() == b.headers.size() &&
                std::memcmp(a.headers.data(),
                            b.headers.data(),
                            a.headers.size() * sizeof(BlockHeader)) == 0,
            label + ": block headers differ");
  }

  // Samples, accessors, headers and transmission IDs of a dwell against a configured one.
  void equal(const Dwell& dwell, const Dwell& configured_dwell, const std::string& label) {
    same(dwell, configured_dwell, label);
    same_headers(dwell, configured_dwell, label);
    require(dwell.window_ids == configured_dwell.window_ids, label + ": transmission IDs differ");
  }

  // A polynomial receiver phase error after the noise, for the IDs from 1 + `offset`.
  Overrides phase_error(std::int64_t offset) {
    return {{"models.receiver_phase",
             "{type: curf.simulation.receiver.phase_error, params: {mode: polynomial, "
             "first_transmission_id: " +
                 std::to_string(1 + offset) +
                 ", transmission_count: 64, quadratic_rad: 0.4, cubic_rad: -0.3}}"},
            {"stages.receive.models.effects", "[receiver_noise, receiver_phase]"}};
  }

  // Each timing change in a re-arm (dwells 1 and 2) and in a restage (dwell 0, then a re-arm)
  // against configured pipelines; then a PRF change with a receiver phase error.
  void timing() {
    const Spec base;
    const std::int64_t first_ns = base.duration_ns();
    const Dwell unchanged1 = reference(configured(base, 2, 64, kEpoch + first_ns), 64);
    std::vector<std::pair<std::string, Spec>> cases;
    Spec prf;
    prf.prf_hz = 8000.0;
    cases.emplace_back("a PRF", prf);
    Spec staggered;
    staggered.pattern = {1.0e-4, 1.25e-4};
    cases.emplace_back("a staggered PRI", staggered);
    Spec jitter;
    jitter.jitter_bound_s = 2.0e-6;
    jitter.jitter_seed = 9;
    cases.emplace_back("a jitter bound and seed", jitter);
    Spec gate;
    gate.axis0 = 3.0e-6;
    cases.emplace_back("a range gate start", gate);
    Spec all;
    all.prf_hz = 12500.0;
    all.jitter_bound_s = 1.0e-6;
    all.jitter_seed = 4;
    all.axis0 = 1.5e-6;
    cases.emplace_back("a PRF, jitter and range gate together", all);
    for (const auto& [label, spec] : cases) {
      {
        Prepared prepared({});
        same(prepared.run(), reference(configured(base, 1, 0, kEpoch), 64), label + ": dwell 0");
        Entry entry(timeline_entry(spec));
        accepted(prepared.session().rearm(entry.update()), label + ": re-arm");
        const Dwell first = prepared.run();
        const std::int64_t epoch1 = kEpoch + first_ns;
        equal(first, reference(configured(spec, 2, 64, epoch1), 64), label + ": re-armed dwell 1");
        require(first.iq != unchanged1.iq || first.pulse_times_s != unchanged1.pulse_times_s,
                label + ": the change changed nothing");
        accepted(prepared.session().rearm({}), label + ": re-arm without entries");
        const Dwell second = prepared.run();
        equal(second,
              reference(configured(spec, 3, 128, epoch1 + spec.duration_ns()), 64),
              label + ": dwell 2 keeps it");
      }
      {
        Prepared prepared({});
        Entry entry(timeline_entry(spec));
        accepted(prepared.session().restage(entry.update()), label + ": restage");
        equal(prepared.run(), reference(configured(spec, 1, 0, kEpoch), 64), label + ": restaged");
        accepted(prepared.session().rearm({}), label + ": re-arm after the restage");
        equal(prepared.run(),
              reference(configured(spec, 2, 64, kEpoch + spec.duration_ns()), 64),
              label + ": the re-arm after the restage");
      }
      std::printf("%s: re-armed and restaged dwells equal configured pipelines\n", label.c_str());
    }
    // A receiver phase error follows the same IDs: a PRF change keeps it in step.
    {
      Prepared prepared(phase_error(0));
      prepared.run();
      Entry entry(timeline_entry(prf));
      accepted(prepared.session().rearm(entry.update()), "a PRF with a phase error");
      const std::int64_t epoch1 = kEpoch + first_ns;
      equal(prepared.run(),
            reference(with(configured(prf, 2, 64, epoch1), phase_error(64)), 64),
            "a PRF with a phase error, dwell 1");
      accepted(prepared.session().rearm({}), "the next re-arm with a phase error");
      equal(prepared.run(),
            reference(with(configured(prf, 3, 128, epoch1 + prf.duration_ns()), phase_error(128)),
                      64),
            "a PRF with a phase error, dwell 2");
    }
    std::printf("a PRF with a receiver phase error: equal to configured pipelines\n");
  }

  // The pulse count in re-arms and in a restage: blocks of the prepared shape, dwells equal to
  // configured pipelines, no transmission ID repeated.
  void count() {
    const std::vector<std::int64_t> counts{48, 96, 160, 64, 1};
    const std::vector<std::size_t> blocks{1, 2, 3, 1, 1};
    Prepared prepared({});
    require(prepared.session().block_count() == 1, "64 pulses did not prepare one block");
    std::vector<Dwell> dwells{prepared.run()};
    std::int64_t epoch = kEpoch, offset = 0;
    Spec previous;
    for (std::size_t k = 0; k < counts.size(); ++k) {
      epoch += previous.duration_ns();
      offset += previous.step();
      Spec spec;
      spec.pulses = counts[k];
      spec.prf_hz = 40000.0;  // The dwells stay within the knots.
      const std::string label = std::to_string(counts[k]) + " pulses";
      Entry entry(timeline_entry(spec));
      accepted(prepared.session().rearm(entry.update()), label);
      require(prepared.session().block_count() == blocks[k],
              label + ": " + std::to_string(prepared.session().block_count()) +
                  " blocks, expected " + std::to_string(blocks[k]));
      const Dwell dwell = prepared.run(spec.pulses);
      const auto collection = static_cast<std::int64_t>(k) + 2;
      same(dwell,
           reference(configured(spec, collection, offset, epoch), spec.pulses),
           label + ": against a pipeline configured for it");
      equal(
          dwell,
          reference(
              configured(spec, collection, offset, epoch, std::min<std::int64_t>(64, spec.pulses)),
              spec.pulses),
          label + ": against one configured with blocks of 64");
      signal_present(dwell, label);
      dwells.push_back(dwell);
      previous = spec;
      std::printf("%s: %zu blocks, equal to configured pipelines\n", label.c_str(), blocks[k]);
    }
    // A later re-arm without entries keeps the count.
    epoch += previous.duration_ns();
    offset += previous.step();
    accepted(prepared.session().rearm({}), "a re-arm without entries");
    equal(
        prepared.run(previous.pulses),
        reference(configured(previous, static_cast<std::int64_t>(counts.size()) + 2, offset, epoch),
                  previous.pulses),
        "the count stays");
    std::vector<std::int64_t> ids;
    for (const Dwell& dwell : dwells)
      ids.insert(ids.end(), dwell.window_ids.begin(), dwell.window_ids.end());
    std::sort(ids.begin(), ids.end());
    require(std::adjacent_find(ids.begin(), ids.end()) == ids.end(),
            "a transmission ID repeats across the dwells");
    // A restage with another count: the configured dwell with 32 pulses.
    {
      Prepared restaged({});
      Spec spec;
      spec.pulses = 32;
      Entry entry(timeline_entry(spec));
      accepted(restaged.session().restage(entry.update()), "a restage with 32 pulses");
      equal(restaged.run(32),
            reference(configured(spec, 1, 0, kEpoch), 32),
            "restaged with 32 pulses");
      accepted(restaged.session().rearm({}), "a re-arm after the restage");
      equal(restaged.run(32),
            reference(configured(spec, 2, 32, kEpoch + spec.duration_ns()), 32),
            "the re-arm after a restage with 32 pulses");
    }
    std::printf("a restage with 32 pulses: equal to configured pipelines\n");
  }

  // Listed IDs of other counts and maxima: the offsets are the running sum of max(T).
  void shift() {
    Spec first;
    Spec listed;
    listed.pulses = 20;
    for (std::int64_t i = 0; i < 20; ++i) listed.ids.push_back(500 - (i * 7) % 20 * 23);
    Spec last;
    Prepared prepared({});
    const std::vector<Spec> specs{first, listed, last, listed};
    std::int64_t epoch = kEpoch, offset = 0;
    std::vector<std::int64_t> ids;
    for (std::size_t k = 0; k < specs.size(); ++k) {
      const Spec& spec = specs[k];
      const std::string label = "dwell " + std::to_string(k);
      if (k) {
        Entry entry(timeline_entry(spec));
        accepted(prepared.session().rearm(entry.update()), label);
      }
      const Dwell dwell = prepared.run(spec.pulses);
      equal(
          dwell,
          reference(configured(spec, static_cast<std::int64_t>(k) + 1, offset, epoch), spec.pulses),
          label + ": against a pipeline configured with its IDs and offset " +
              std::to_string(offset));
      ids.insert(ids.end(), dwell.window_ids.begin(), dwell.window_ids.end());
      epoch += spec.duration_ns();
      offset += spec.step();
    }
    std::sort(ids.begin(), ids.end());
    require(std::adjacent_find(ids.begin(), ids.end()) == ids.end(),
            "a transmission ID repeats across the dwells");
    std::printf("listed IDs of other counts: offsets 0, 64, 564, 628; no ID repeated\n");
    // With a receiver phase error a count change is refused: the timeline does not report a
    // shift for base IDs other than the configured ones.
    {
      Prepared phased(phase_error(0));
      phased.run();
      Spec shorter;
      shorter.pulses = 48;
      Entry entry(timeline_entry(shorter));
      refused(phased.session().rearm(entry.update()),
              StatusCode::not_supported,
              "receiver_phase: receiver phase error follows the transmission IDs",
              "a count change with a phase error");
      accepted(phased.session().rearm({}), "the re-arm after the refusal");
      same(phased.run(),
           reference(with(configured(first, 2, 64, kEpoch + first.duration_ns()), phase_error(64)),
                     64),
           "the dwell after the refused count change");
    }
  }

  // Timeline entries that stay refused, and counts the blocks cannot follow; nothing changes.
  void refusals() {
    const Spec base;
    const Dwell unchanged1 = reference(configured(base, 2, 64, kEpoch + base.duration_ns()), 64);
    {
      Prepared prepared({});
      prepared.run();
      const auto timing = [](const char* key, const ParamTree& value) {
        return [key, value](ParamTree& tree) { tree.find("timing")->set(key, value); };
      };
      const std::vector<std::pair<std::string, std::function<void(ParamTree&)>>> changes{
          {"a sample count", [](ParamTree& tree) { tree.set("sample_count", std::int64_t{128}); }},
          {"a sample step", [](ParamTree& tree) { tree.set("axis_step", 4.0e-8); }},
          {"history pulses",
           [](ParamTree& tree) {
             tree.find("timing")->set("fill_count", std::int64_t{1});
             tree.find("timing")->set("lookback_s", 1.5e-4);
           }},
          {"a look-back", timing("lookback_s", 1.5e-4)},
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
        ParamTree tree = timeline_entry(base);
        edit(tree);
        Entry entry(std::move(tree));
        refused(prepared.session().rearm(entry.update()),
                StatusCode::not_supported,
                "timeline: timeline parameters other than carrier_hz, peak_power_w, tx_loss, "
                "axis0 and the pulse timing",
                "a timeline entry with " + label);
      }
      accepted(prepared.session().rearm({}), "re-arm after the refusals");
      same(prepared.run(), unchanged1, "the next dwell after refused timeline entries");
    }
    std::printf("refused timeline entries change nothing\n");
    // Authored blocks (no memory plan) keep their windows.
    {
      const std::string text = reference_without_plan();
      Prepared prepared({}, text);
      prepared.run();
      Spec longer;
      longer.pulses = 96;
      Entry entry(timeline_entry(longer));
      refused(prepared.session().rearm(entry.update()),
              StatusCode::not_supported,
              "timeline: re-arm would change the collection's window count: only a memory "
              "plan's partition",
              "a count change on authored blocks");
      // The same timing with the count kept is accepted.
      Spec faster;
      faster.prf_hz = 8000.0;
      Entry kept(timeline_entry(faster));
      accepted(prepared.session().rearm(kept.update()), "a PRF change on authored blocks");
      same(prepared.run(),
           reference(configured(faster, 2, 64, kEpoch + base.duration_ns()), 64, text),
           "a PRF change on authored blocks");
    }
    std::printf("a count change on authored blocks: refused\n");
    // More blocks than the composer allows (two of 64 windows).
    {
      Prepared prepared({}, reference_yaml(), 2);
      prepared.run();
      Spec longer;
      longer.pulses = 200;
      Entry entry(timeline_entry(longer));
      refused(prepared.session().rearm(entry.update()),
              StatusCode::not_supported,
              "the collection needs more blocks than the plan allows",
              "a count beyond the plan's block bound");
      Spec within;
      within.pulses = 128;
      Entry fits(timeline_entry(within));
      accepted(prepared.session().rearm(fits.update()), "a count within the block bound");
      require(prepared.session().block_count() == 2, "128 pulses did not run as two blocks");
      same(prepared.run(128),
           reference(configured(within, 2, 64, kEpoch + base.duration_ns()), 128),
           "128 pulses within the block bound");
    }
    std::printf("a count beyond the plan's block bound: refused\n");
    // A declared natural unit (the timeline's: the 64-window collection) does not fit another
    // count, as a pipeline prepared for that count would refuse it.
    {
      Prepared prepared({{"execution.memory_plan.natural_unit_windows", "64"}});
      prepared.run();
      Spec shorter;
      shorter.pulses = 48;
      Entry entry(timeline_entry(shorter));
      refused(prepared.session().rearm(entry.update()),
              StatusCode::not_supported,
              "the declared natural unit does not fit the collection",
              "a count other than the declared natural unit");
      Spec faster;
      faster.prf_hz = 8000.0;
      Entry kept(timeline_entry(faster));
      accepted(prepared.session().rearm(kept.update()), "a PRF change with a declared unit");
      same(prepared.run(),
           reference(configured(faster, 2, 64, kEpoch + base.duration_ns()), 64),
           "a PRF change with a declared unit");
    }
    std::printf("a count other than the declared natural unit: refused\n");
  }

  // A refusal after the timeline took a new layout restores it exactly.
  constexpr Epoch kTooLate{std::numeric_limits<std::int64_t>::max()};

  void restores() {
    // Block epochs one nanosecond after the timeline's make a start at kTooLate overflow.
    const auto shifted = [](Overrides edits, std::int64_t pulses, std::int64_t epoch) {
      edits.emplace_back("execution.blocks", block_text(pulses, epoch + 1));
      return edits;
    };
    Spec changed;
    changed.pulses = 96;
    changed.prf_hz = 12500.0;
    changed.jitter_bound_s = 1.0e-6;
    changed.jitter_seed = 3;
    changed.axis0 = 3.0e-6;
    Spec accepted_spec;
    accepted_spec.pulses = 48;
    const Spec base;
    Prepared prepared(shifted({}, 64, kEpoch));
    prepared.run();
    {
      Entry entry(timeline_entry(changed));
      refused(prepared.session().rearm(entry.update(kTooLate)),
              StatusCode::invalid_argument,
              "re-arm block epochs exceed the Epoch range",
              "a new layout refused late");
      Entry again(timeline_entry(changed));
      refused(prepared.session().rearm(again.update(kTooLate)),
              StatusCode::invalid_argument,
              "re-arm block epochs exceed the Epoch range",
              "a second late refusal in a row");
    }
    accepted(prepared.session().rearm({}), "a re-arm without entries");
    std::int64_t epoch = kEpoch + base.duration_ns();
    same(prepared.run(),
         reference(shifted(configured(base, 2, 64, epoch), 64, epoch), 64),
         "after late refusals: the configured layout");
    // After an accepted count change, a late refusal restores that one.
    Entry entry(timeline_entry(accepted_spec));
    accepted(prepared.session().rearm(entry.update()), "48 pulses");
    epoch += base.duration_ns();
    same(prepared.run(48),
         reference(shifted(configured(accepted_spec, 3, 128, epoch), 48, epoch), 48),
         "48 pulses");
    {
      Entry late(timeline_entry(changed));
      refused(prepared.session().rearm(late.update(kTooLate)),
              StatusCode::invalid_argument,
              "re-arm block epochs exceed the Epoch range",
              "a new layout refused late after 48 pulses");
    }
    accepted(prepared.session().rearm({}), "a re-arm without entries after 48 pulses");
    epoch += accepted_spec.duration_ns();
    same(prepared.run(48),
         reference(shifted(configured(accepted_spec, 4, 176, epoch), 48, epoch), 48),
         "after a late refusal: the accepted 48-pulse layout");
    std::printf("late refusals restore the layout exactly\n");
  }

  const std::map<std::string, std::function<void()>> kChecks{{"timing", timing},
                                                             {"count", count},
                                                             {"shift", shift},
                                                             {"refusals", refusals},
                                                             {"restores", restores}};
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 || !kChecks.contains(argv[1])) {
    std::fprintf(stderr, "usage: %s CHECK\n", argv[0]);
    return 2;
  }
  try {
    kChecks.at(argv[1])();
    std::printf("session.timing.%s: PASS\n", argv[1]);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "session.timing.%s: FAIL: %s\n", argv[1], error.what());
    return 1;
  }
}
