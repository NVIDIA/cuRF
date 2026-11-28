// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Transmission IDs as rules.
 *
 * - equivalence (GPU): for PD fixed PRF with and without fills, staggered PRI, jitter on and
 *   off, and FD fixed PRF, a timeline with timing.first_transmission_id answers every query
 *   (description, windows, transmissions, transmit history) exactly as one with the same IDs
 *   listed, before and after one re-arm (fast time; FD refuses re-arm the same way).
 * - refusals: both ID forms, neither, a nonpositive first ID, an overflowing ID range,
 *   first_transmission_id with explicit pulse_times_s, and duplicate listed IDs (one message
 *   for all) in the explicit, PD and FD paths.
 * - phase_error: the receiver phase-error model's exclusivity, range and duplicate refusals.
 *   Its generated-equals-listed output is checked by physics.pipeline.receiver.
 * - nominal_jones: every timeline domain (fast time, stepped FD, dechirped) takes, normalizes
 *   and reports nominal_rx_jones, and refuses a zero or malformed one.
 *
 * - id_offset (GPU): with authored IDs T, M = max(T), a fast-time timeline with collection_id
 *   + k and transmission_id_offset k M answers every query as one re-armed k times and as one
 *   configured with the IDs T + k M (PD fixed and staggered PRI, fills, jitter, explicit times;
 *   k = 1, 2), and its next two re-arms stage and answer as the re-armed one's; an offset of
 *   100 equals the IDs T + 100 and re-arms to T + 100 + M; refusals for stepped FD, a negative
 *   offset, an offset that overflows the IDs (INT64_MAX - M + 1 and INT64_MAX; INT64_MAX - M is
 *   accepted), and a re-arm past the ID range (work_limit, changing nothing): with
 *   O = INT64_MAX - 2M one re-arm reaches the ID INT64_MAX and the next is refused.
 *
 * - dechirped_adc: the ADC window of a dechirped timeline lies within each ramp. The schema
 *   refuses a negative axis0 and accepts 0 (a fast-time timeline still accepts a negative
 *   axis0); binding the 20 us ramp refuses a last sample at 20.25 us and accepts 19.75 us.
 *
 * Usage: curf_timeline_ids_test
 *   equivalence|refusals|phase_error|nominal_jones|dechirped_adc|id_offset
 */
#include <array>
#include <cstdio>
#include <cstring>
#include <curf/contracts/data.hpp>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/executor.hpp>
#include <curf/simulator/runtime/run_context.hpp>
#include <curf/simulator/scene/models.hpp>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
  using namespace curf;

  void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
  }
  void ok(Status status, const std::string& what) {
    require(is_ok(status), what + ": " + (status.message ? status.message : ""));
  }

  constexpr char kPdCommon[] =
      "domain: fast_time\ncollection_id: 11\nfirst_window: 0\nepoch_gps_ns: 1400000000000000000\n"
      "carrier_hz: 1.0e10\npeak_power_w: 1000.0\nreceiver_id: 1\ntransmitter_id: 1\n"
      "tx_phase_ref_id: 1\nrx_phase_ref_id: 1\nsample_count: 64\naxis0: 1.0e-6\n"
      "axis_step: 1.0e-8\n";
  constexpr char kFdCommon[] =
      "domain: fd_stepped\ncollection_id: 11\nfirst_window: 0\nepoch_gps_ns: 1400000000000000000\n"
      "carrier_hz: 1.0e10\npeak_power_w: 1000.0\nreceiver_id: 1\ntransmitter_id: 1\n"
      "tx_phase_ref_id: 1\nrx_phase_ref_id: 1\nsample_count: 16\naxis0: 9.9e9\naxis_step: 1.0e6\n"
      "srp_scene_m: [[0, 0, 0]]\nsar_afdop: [1.0]\nsar_toa1_s: [-1.0e-7]\nsar_toa2_s: [1.0e-7]\n";

  // "[a, b, ...]" for the IDs a fill-first history lists under the rule F.
  std::string listed(std::int64_t first, int windows, int fills) {
    std::string out = "[";
    for (int row = 0; row < fills + windows; ++row) {
      const std::int64_t id = row < fills ? first + windows + row : first + (row - fills);
      out += (row ? ", " : "") + std::to_string(id);
    }
    return out + "]";
  }

  // One registry with the simulation types; creates models from YAML params.
  class Models {
   public:
    Models() { ok(scene::register_types(registry_), "register simulation types"); }
    ~Models() {
      for (config::Document* document : documents_) config::destroy_document(document);
    }

    // Parse, normalize and create; on failure `message` holds the error text.
    Status create(const char* type,
                  const std::string& yaml,
                  ModelObject& out,
                  std::string& message) {
      RegisteredType registered{};
      ok(registry_.find(type, registered), type);
      config::Document* tree = nullptr;
      config::Error error{};
      Status status = config::parse_yaml_tree(param_string(yaml), tree, error);
      if (!is_ok(status)) {
        message = error.message;
        return status;
      }
      documents_.push_back(tree);
      config::Document* normalized = nullptr;
      status =
          config::normalize_params(*registered.schema, config::params(*tree), normalized, error);
      if (!is_ok(status)) {
        message = std::string(error.path) + ": " + error.message;
        return status;
      }
      documents_.push_back(normalized);
      status = registry_.create_model(type, config::params(*normalized), out);
      if (!is_ok(status)) message = status.message ? status.message : "";
      return status;
    }

   private:
    Registry registry_;
    std::vector<config::Document*> documents_;
  };

  // Host rank-1 or rank-2 storage for one query field.
  struct HostField {
    std::vector<std::byte> bytes;
    TensorView view{};
    HostField(DType dtype, std::size_t element, std::int64_t rows, std::int64_t columns = 0) {
      bytes.assign(element * static_cast<std::size_t>(rows) * (columns ? columns : 1),
                   std::byte{0});
      view.data = bytes.data();
      view.dtype = dtype;
      view.device = Device::host;
      view.device_id = -1;
      view.rank = columns ? 2 : 1;
      view.shape[0] = rows;
      view.shape[1] = columns;
    }
  };

  template <class T>
  void append(std::vector<std::byte>& out, const T& value) {
    const auto* bytes = reinterpret_cast<const std::byte*>(&value);
    out.insert(out.end(), bytes, bytes + sizeof(T));
  }

  void append_description(std::vector<std::byte>& out, const TimelineDescription& d) {
    append(out, d.domain);
    append(out, d.sample_count);
    append(out, d.axis0);
    append(out, d.axis_step);
    append(out, d.collection_id);
    append(out, d.collection_epoch.gps_ns);
    append(out, d.first_window);
    append(out, d.planned_windows);
    append(out, d.carrier_hz);
    append(out, d.pri_s);
    append(out, d.lookback_s);
    append(out, d.tx_loss);
    append(out, d.receiver_id);
    append(out, d.transmitter_id);
    append(out, d.tx_phase_ref_id);
    append(out, d.rx_phase_ref_id);
    append(out, d.nominal_rx_jones);
    append(out, d.nominal_rx_jones_authored);
    append(out, d.bounded);
    append(out, d.uniform_pri);
    append(out, d.constant_carrier);
  }

  // Every non-pose transmission field of `rows` rows, plus the row count.
  void append_slice(std::vector<std::byte>& out,
                    std::int32_t capacity,
                    const std::function<Status(TransmitSlice&)>& query) {
    HostField ids(DType::i64, 8, capacity), times(DType::f64, 8, capacity),
        carrier(DType::f64, 8, capacity), power(DType::f32, 4, capacity),
        transmitter(DType::u32, 4, capacity), kind(DType::u8, 1, capacity),
        config(DType::u32, 4, capacity), waveform(DType::u32, 4, capacity),
        beam(DType::u32, 4, capacity), pattern(DType::u32, 4, capacity),
        phase(DType::u32, 4, capacity);
    TransmitSlice slice{};
    slice.count = capacity;
    slice.transmission_id = ids.view;
    slice.TxTime = times.view;
    slice.carrier_hz = carrier.view;
    slice.peak_power_w = power.view;
    slice.transmitter_id = transmitter.view;
    slice.kind = kind.view;
    slice.tx_config_id = config.view;
    slice.waveform_id = waveform.view;
    slice.beam_cmd_id = beam.view;
    slice.tx_pattern_id = pattern.view;
    slice.tx_phase_ref_id = phase.view;
    const Status result = query(slice);
    append(out, result.code);
    if (!is_ok(result)) return;
    append(out, slice.count);
    for (const HostField* field : {&ids,
                                   &times,
                                   &carrier,
                                   &power,
                                   &transmitter,
                                   &kind,
                                   &config,
                                   &waveform,
                                   &beam,
                                   &pattern,
                                   &phase}) {
      const std::size_t used = field->bytes.size() / static_cast<std::size_t>(capacity) *
                               static_cast<std::size_t>(slice.count);
      out.insert(out.end(), field->bytes.begin(), field->bytes.begin() + used);
    }
  }

  // Everything a timeline answers: description, windows, every transmission, and the
  // transmit history of the whole collection and of each window.
  std::vector<std::byte> snapshot(const IModel* model, std::int32_t rows) {
    const auto* timeline = dynamic_cast<const ITimeline*>(model);
    require(timeline != nullptr, "the model is not an ITimeline");
    std::vector<std::byte> out;
    TimelineDescription description{};
    ok(timeline->describe(description), "describe");
    append_description(out, description);
    const std::int64_t windows = timeline->total_windows();
    append(out, windows);
    const Epoch epoch = description.collection_epoch;
    const auto count = static_cast<std::int32_t>(windows);

    HostField nominal(DType::i64, 8, count), receive(DType::f64, 8, count),
        sc0(DType::f64, 8, count), scss(DType::f64, 8, count), beam(DType::u32, 4, count),
        phase(DType::u32, 4, count), srp(DType::f64, 8, count, 3), fdop(DType::f64, 8, count),
        frr1(DType::f64, 8, count), frr2(DType::f64, 8, count), toa1(DType::f64, 8, count),
        toa2(DType::f64, 8, count), tropo(DType::f64, 8, count);
    Windows view{};
    view.NominalTx = nominal.view;
    view.RcvTime = receive.view;
    view.SC0 = sc0.view;
    view.SCSS = scss.view;
    view.RxBeamId = beam.view;
    view.RxPhaseRefId = phase.view;
    WindowSar sar{};
    sar.SRPPos = srp.view;
    sar.aFDOP = fdop.view;
    sar.aFRR1 = frr1.view;
    sar.aFRR2 = frr2.view;
    sar.TOA1 = toa1.view;
    sar.TOA2 = toa2.view;
    sar.TDTropoSRP = tropo.view;
    ok(timeline->windows(description.first_window, count, epoch, view, sar), "windows");
    for (const HostField* field :
         {&nominal, &receive, &sc0, &scss, &beam, &phase, &srp, &fdop, &toa1, &toa2})
      out.insert(out.end(), field->bytes.begin(), field->bytes.end());

    append_slice(out, rows, [&](TransmitSlice& slice) {
      return timeline->transmissions({epoch.gps_ns - 1000000000},
                                     {epoch.gps_ns + 1000000000},
                                     epoch,
                                     slice);
    });
    // transmit_count answers each history query's row count (or its failure)
    // without the rows; the memory planner relies on the two agreeing.
    const auto history = [&](std::int64_t first, std::int32_t windows) {
      append_slice(out, rows, [&](TransmitSlice& slice) {
        const Status status = timeline->transmit_history(first, windows, epoch, slice);
        std::int32_t counted = -1;
        const Status count_status = timeline->transmit_count(first, windows, counted);
        require(count_status.code == status.code && (!is_ok(status) || counted == slice.count),
                "transmit_count differs from the transmit_history rows");
        return status;
      });
    };
    history(description.first_window, count);
    for (std::int32_t window = 0; window < count; ++window)
      history(description.first_window + window, 1);
    return out;
  }

  // A stage that only binds one timeline, so the executor prepares it.
  class BindingStage final : public IStage {
   public:
    StageInfo info() const noexcept override {
      static constexpr ModelSlotInfo slot{"timeline", "ITimeline", 1, 0, 0};
      return {"test.timeline_binding", nullptr, 0, nullptr, 0, &slot, 1, 0, {}};
    }
    Status configure(const Params&, const ModelBindings&) noexcept override { return success(); }
    Status prepare(const RunContext&) noexcept override { return success(); }
    Status execute(BlockContext&, const Inputs&, Outputs&) noexcept override { return success(); }
    Status finish(const RunContext&) noexcept override { return success(); }
  };

  constexpr char kRunContext[] =
      "curf_run_context: {schema: 1}\nrun_id: 7\ndevice: 0\nscenario_id: 1\nscene_version: 1\n"
      "frame: {crs: '', reference_anchor: [0, 0, 0], recenter_origin: [0, 0, 0]}\n"
      "clocks: [{id: 1, origin_gps_ns: 1400000000000000000}]\n"
      "phases: [{id: 1, clock_id: 1, origin_gps_ns: 1400000000000000000, phase_cycles: 0}]\n";

  // One timeline prepared by its own executor, so it can be re-armed.
  struct Prepared {
    RunContextOwner context;
    Pipeline pipeline;
    OneSlotExecutor executor;
    IModel* model = nullptr;

    Prepared(Models& models, const std::string& yaml) {
      config::Error error{};
      ok(RunContextOwner::from_yaml(param_string(kRunContext), context, error), "run context");
      ModelObject handle{};
      std::string message;
      ok(models.create("curf.simulation.timeline", yaml, handle, message), "timeline " + message);
      model = handle.object;
      StageObject stage{new BindingStage,
                        {nullptr, nullptr, [](void*, IStage* p) noexcept { delete p; }},
                        {}};
      static constexpr Params params{ParamKind::null, {}};
      ModelAttachment binding{0, &handle, nullptr};
      std::size_t index = 0;
      const Status added = pipeline.add({&stage, &params, &binding, 1}, index);
      if (!is_ok(added)) {
        destroy_stage(stage);
        destroy_model(handle);
        ok(added, "pipeline add");
      }
      ok(pipeline.seal(), "seal");
      RunContext run{};
      ok(context.context(run), "run context view");
      ExecutorOptions options;
      options.device_budget_bytes = std::size_t{64} << 20;
      options.pinned_budget_bytes = std::size_t{16} << 20;
      options.host_budget_bytes = std::size_t{64} << 20;
      ok(executor.prepare(pipeline, run, options, context.owner()), "executor prepare");
    }
    ~Prepared() { (void)executor.drain(); }

    // Stage and commit the next collection from its default start; the staged
    // description and dwell, or the refusal code, are appended to `out`.
    bool rearm(std::vector<std::byte>& out) {
      auto* restart = dynamic_cast<ICollectionTimeline*>(model);
      auto* start = dynamic_cast<ICollectionStart*>(model);
      require(restart && start, "the timeline cannot re-arm");
      CollectionStart next{};
      const Status status = restart->next_collection(nullptr, next);
      append(out, status.code);
      if (!is_ok(status)) {
        out.insert(
            out.end(),
            reinterpret_cast<const std::byte*>(status.message),
            reinterpret_cast<const std::byte*>(status.message) + std::strlen(status.message));
        return false;
      }
      append_description(out, next.timeline);
      append(out, next.dwell);
      ok(start->check_collection_start(next), "check collection start");
      ok(start->apply_collection_start(next), "apply collection start");
      return true;
    }
  };

  struct Case {
    const char* name;
    std::string common, timing;  // timing without first_transmission_id
    int windows, fills;
  };

  void equivalence() {
    Models models;
    const std::string fixed = "{mode: fixed_prf, pulse_count: 16, start_time_s: 0.0, prf_hz: 20000";
    const std::vector<Case> cases = {
        {"PD fixed PRF", kPdCommon, fixed, 16, 0},
        {"PD fixed PRF with fills",
         kPdCommon,
         fixed + ", fill_count: 3, lookback_s: 1.4e-4",
         16,
         3},
        {"PD staggered PRI",
         kPdCommon,
         "{mode: staggered_pri, pulse_count: 16, start_time_s: 1.0e-3, pri_pattern_s: [5.0e-5, "
         "6.0e-5, 7.0e-5], fill_count: 2, lookback_s: 1.0e-4",
         16,
         2},
        {"PD jitter", kPdCommon, fixed + ", jitter_bound_s: 1.0e-6, jitter_seed: 3", 16, 0},
        {"PD jitter with fills",
         kPdCommon,
         fixed + ", jitter_bound_s: 1.0e-6, jitter_seed: 3, fill_count: 3, lookback_s: 1.25e-4",
         16,
         3},
        {"FD fixed PRF", kFdCommon, fixed, 16, 0},
    };
    // Negative control: IDs one higher answer differently.
    {
      const std::string common = std::string(kPdCommon) + "timing: " + fixed;
      Prepared a(models, common + ", first_transmission_id: 1000}\n"),
          b(models, common + "}\ntransmission_ids: " + listed(1001, 16, 0) + "\n");
      require(snapshot(a.model, 16) != snapshot(b.model, 16), "the snapshot misses the IDs");
    }
    for (const Case& c : cases) {
      constexpr std::int64_t first = 1000;
      const std::string generated = c.common + "timing: " + c.timing +
                                    ", first_transmission_id: " + std::to_string(first) + "}\n";
      const std::string list = c.common + "timing: " + c.timing +
                               "}\ntransmission_ids: " + listed(first, c.windows, c.fills) + "\n";
      Prepared a(models, generated), b(models, list);
      const std::int32_t rows = c.windows + c.fills;
      require(snapshot(a.model, rows) == snapshot(b.model, rows),
              std::string(c.name) + ": generated and listed IDs answer differently");
      std::vector<std::byte> staged_a, staged_b;
      const bool rearmed = a.rearm(staged_a);
      b.rearm(staged_b);
      // Stepped FD refuses re-arm, the same way for both forms.
      require(rearmed == (c.common == kPdCommon),
              std::string(c.name) + ": unexpected re-arm result");
      require(staged_a == staged_b, std::string(c.name) + ": re-arm stages differently");
      require(snapshot(a.model, rows) == snapshot(b.model, rows),
              std::string(c.name) + ": re-armed timelines answer differently");
      std::printf("%s: generated == listed, before and after re-arm\n", c.name);
    }
  }

  // `yaml` with collection ID 11 + `collections`, the epoch `epoch`, and every transmission
  // ID moved by `offset` (the rule's first ID moved, or each listed ID).
  std::string moved(std::string yaml,
                    std::int64_t collections,
                    std::int64_t epoch,
                    std::int64_t offset) {
    const auto swap = [&](const std::string& from, const std::string& to) {
      const std::size_t at = yaml.find(from);
      require(at != std::string::npos, "the case lacks " + from);
      yaml.replace(at, from.size(), to);
    };
    swap("collection_id: 11", "collection_id: " + std::to_string(11 + collections));
    swap("epoch_gps_ns: 1400000000000000000", "epoch_gps_ns: " + std::to_string(epoch));
    const std::size_t first = yaml.find("first_transmission_id: ");
    if (first != std::string::npos) {
      const std::size_t begin = first + std::strlen("first_transmission_id: ");
      const std::size_t end = yaml.find_first_not_of("0123456789", begin);
      const std::int64_t id = std::stoll(yaml.substr(begin, end - begin));
      yaml.replace(begin, end - begin, std::to_string(id + offset));
      return yaml;
    }
    const std::size_t list = yaml.find("transmission_ids: [");
    require(list != std::string::npos, "the case has no IDs");
    const std::size_t begin = list + std::strlen("transmission_ids: [");
    const std::size_t end = yaml.find(']', begin);
    std::string ids;
    for (std::size_t at = begin; at < end;) {
      const std::size_t stop = std::min(yaml.find(',', at), end);
      ids += (ids.empty() ? "" : ", ") +
             std::to_string(std::stoll(yaml.substr(at, stop - at)) + offset);
      at = stop + 1;
    }
    yaml.replace(begin, end - begin, ids);
    return yaml;
  }

  // `yaml` with collection ID 11 + `collections`, the epoch `epoch` and
  // transmission_id_offset `offset`; the authored IDs stay.
  std::string offset_by(std::string yaml,
                        std::int64_t collections,
                        std::int64_t epoch,
                        std::int64_t offset) {
    yaml = moved(yaml, collections, epoch, 0);
    return yaml + "transmission_id_offset: " + std::to_string(offset) + "\n";
  }

  std::int64_t epoch_of(const IModel* model) {
    TimelineDescription now{};
    ok(dynamic_cast<const ITimeline*>(model)->describe(now), "describe");
    return now.collection_epoch.gps_ns;
  }

  // transmission_id_offset O. With the authored IDs T and M = max(T):
  // - a timeline with collection_id + k and O = k M answers every query as a timeline re-armed
  //   k times and as one configured with the IDs T + k M (k = 1, 2), and its next two re-arms
  //   stage and answer as the re-armed timeline's (the explicit one continues from its own
  //   largest ID instead);
  // - O = 100, not a multiple of M, equals the IDs T + 100 configured explicitly, and its
  //   re-arm continues with T + 100 + M;
  // - refusals: stepped FD, a negative offset, an offset that overflows the IDs.
  void id_offset() {
    Models models;
    const std::string fixed = "{mode: fixed_prf, pulse_count: 16, start_time_s: 0.0, prf_hz: 20000";
    struct OffsetCase {
      const char* name;
      std::string yaml;
      std::int64_t largest;  // M = max(T)
      std::int32_t rows;
    };
    const std::string pd = kPdCommon;
    std::string explicit_times = "pulse_times_s: [", explicit_ids = "transmission_ids: [";
    for (int i = 0; i < 16; ++i) {
      explicit_times += (i ? ", " : "") + std::to_string(5.0e-5 * i);
      explicit_ids += (i ? ", " : "") + std::to_string(40 + 3 * i);
    }
    const std::vector<OffsetCase> cases = {
        {"PD fixed PRF", pd + "timing: " + fixed + ", first_transmission_id: 1000}\n", 1015, 16},
        {"PD fixed PRF with fills",
         pd + "timing: " + fixed + ", fill_count: 3, lookback_s: 1.4e-4}\ntransmission_ids: " +
             listed(1000, 16, 3) + "\n",
         1018,
         19},
        {"PD jitter",
         pd + "timing: " + fixed +
             ", jitter_bound_s: 1.0e-6, jitter_seed: 3, "
             "first_transmission_id: 1000}\n",
         1015,
         16},
        {"PD jitter with fills",
         pd + "timing: " + fixed +
             ", jitter_bound_s: 1.0e-6, jitter_seed: 3, fill_count: 3, "
             "lookback_s: 1.25e-4, first_transmission_id: 1000}\n",
         1018,
         19},
        {"PD staggered PRI with fills",
         pd + "timing: {mode: staggered_pri, pulse_count: 16, start_time_s: 1.0e-3, "
              "pri_pattern_s: [5.0e-5, 6.0e-5, 7.0e-5], fill_count: 2, lookback_s: 1.0e-4, "
              "first_transmission_id: 7}\n",
         24,
         18},
        {"explicit times", pd + explicit_times + "]\n" + explicit_ids + "]\n", 85, 16},
    };
    for (const OffsetCase& c : cases) {
      for (const std::int64_t k : {1, 2}) {
        Prepared rearmed(models, c.yaml);
        for (std::int64_t i = 0; i < k; ++i) {
          std::vector<std::byte> ignored;
          require(rearmed.rearm(ignored), std::string(c.name) + ": re-arm");
        }
        const std::int64_t epoch = epoch_of(rearmed.model);
        Prepared offset(models, offset_by(c.yaml, k, epoch, k * c.largest));
        Prepared listed_ids(models, moved(c.yaml, k, epoch, k * c.largest));
        const std::vector<std::byte> expected = snapshot(rearmed.model, c.rows);
        require(snapshot(offset.model, c.rows) == expected,
                std::string(c.name) + ": offset " + std::to_string(k) +
                    " M differs from the re-armed timeline");
        require(snapshot(listed_ids.model, c.rows) == expected,
                std::string(c.name) + ": the IDs T + " + std::to_string(k) +
                    " M differ from the re-armed timeline");
        for (int more = 0; more < 2; ++more) {
          std::vector<std::byte> staged_rearmed, staged_offset, staged_listed;
          require(rearmed.rearm(staged_rearmed) && offset.rearm(staged_offset) &&
                      listed_ids.rearm(staged_listed),
                  std::string(c.name) + ": later re-arm");
          // The descriptions match; CollectionStart::dwell counts each pipeline's own re-arms.
          const auto description = [](std::vector<std::byte> staged) {
            staged.resize(staged.size() - sizeof(std::uint64_t));
            return staged;
          };
          require(description(staged_offset) == description(staged_rearmed),
                  std::string(c.name) + ": the offset timeline's re-arm stages differently");
          require(snapshot(offset.model, c.rows) == snapshot(rearmed.model, c.rows),
                  std::string(c.name) + ": the re-armed offset timeline answers differently");
          require(staged_listed != staged_rearmed,
                  std::string(c.name) + ": explicit IDs continue like the sequence");
        }
        std::printf(
            "%s: offset %lld M == IDs T + %lld M == %lld re-arms, and continues as the "
            "next two dwells\n",
            c.name,
            static_cast<long long>(k),
            static_cast<long long>(k),
            static_cast<long long>(k));
      }

      // An offset that is not a multiple of M, and its re-arm.
      constexpr std::int64_t arbitrary = 100;
      Prepared offset(models, offset_by(c.yaml, 0, 1400000000000000000, arbitrary));
      Prepared listed_ids(models, moved(c.yaml, 0, 1400000000000000000, arbitrary));
      require(snapshot(offset.model, c.rows) == snapshot(listed_ids.model, c.rows),
              std::string(c.name) + ": offset 100 differs from the IDs T + 100");
      std::vector<std::byte> ignored;
      require(offset.rearm(ignored), std::string(c.name) + ": re-arm after offset 100");
      Prepared next(models, moved(c.yaml, 1, epoch_of(offset.model), arbitrary + c.largest));
      require(snapshot(offset.model, c.rows) == snapshot(next.model, c.rows),
              std::string(c.name) + ": the re-arm after offset 100 differs from T + 100 + M");
      std::printf("%s: offset 100 == IDs T + 100; its re-arm == IDs T + 100 + M\n", c.name);
    }

    // Refusals.
    ModelObject handle{};
    std::string message;
    const std::string fd = std::string(kFdCommon) + "timing: " + fixed +
                           ", first_transmission_id: 1}\ntransmission_id_offset: 5\n";
    require(!is_ok(models.create("curf.simulation.timeline", fd, handle, message)),
            "stepped FD accepted transmission_id_offset");
    std::printf("stepped FD transmission_id_offset: refused (%s)\n", message.c_str());
    require(!is_ok(models.create("curf.simulation.timeline",
                                 cases[0].yaml + "transmission_id_offset: -1\n",
                                 handle,
                                 message)),
            "a negative transmission_id_offset was accepted");
    std::printf("negative transmission_id_offset: refused (%s)\n", message.c_str());
    for (const std::size_t index : {std::size_t{0}, std::size_t{5}}) {
      const std::int64_t over = std::numeric_limits<std::int64_t>::max() - cases[index].largest + 1;
      require(!is_ok(models.create(
                  "curf.simulation.timeline",
                  cases[index].yaml + "transmission_id_offset: " + std::to_string(over) + "\n",
                  handle,
                  message)) &&
                  message.find("transmission_id_offset makes the transmission IDs overflow") !=
                      std::string::npos,
              std::string(cases[index].name) + ": an overflowing offset: " + message);
      std::printf("%s: offset INT64_MAX - M + 1 refused (%s)\n",
                  cases[index].name,
                  message.c_str());
      ok(models.create(
             "curf.simulation.timeline",
             cases[index].yaml + "transmission_id_offset: " + std::to_string(over - 1) + "\n",
             handle,
             message),
         std::string(cases[index].name) + ": the largest offset: " + message);
      destroy_model(handle);
    }
    // An offset of INT64_MAX itself is refused at configuration.
    require(
        !is_ok(models.create("curf.simulation.timeline",
                             cases[0].yaml + "transmission_id_offset: " +
                                 std::to_string(std::numeric_limits<std::int64_t>::max()) + "\n",
                             handle,
                             message)) &&
            message.find("transmission_id_offset makes the transmission IDs overflow") !=
                std::string::npos,
        "an offset of INT64_MAX: " + message);
    std::printf("offset INT64_MAX: refused (%s)\n", message.c_str());
    // With O = INT64_MAX - 2M, one re-arm reaches the ID INT64_MAX exactly; the next is refused
    // with work_limit. With O one larger, the first re-arm is refused. A refused re-arm stages
    // nothing: the timeline still answers as before.
    {
      const std::int64_t largest = cases[0].largest;
      const std::int64_t fits = std::numeric_limits<std::int64_t>::max() - 2 * largest;
      Prepared edge(models,
                    cases[0].yaml + "transmission_id_offset: " + std::to_string(fits) + "\n");
      std::vector<std::byte> staged;
      require(edge.rearm(staged), "the last re-arm within the ID range was refused");
      const std::vector<std::byte> answered = snapshot(edge.model, cases[0].rows);
      staged.clear();
      require(!edge.rearm(staged), "a re-arm past INT64_MAX was accepted");
      StatusCode code{};
      std::memcpy(&code, staged.data(), sizeof(code));
      const std::string text(reinterpret_cast<const char*>(staged.data()) + sizeof(code),
                             staged.size() - sizeof(code));
      require(
          code == StatusCode::work_limit &&
              text.find("timeline collection or transmission IDs overflow") != std::string::npos,
          "the re-arm past INT64_MAX was refused with code " +
              std::to_string(static_cast<int>(code)) + ": " + text);
      require(snapshot(edge.model, cases[0].rows) == answered,
              "the refused re-arm changed the timeline");
      std::printf("offset INT64_MAX - 2M: one re-arm to ID INT64_MAX, the next refused (%s)\n",
                  text.c_str());

      Prepared last(models,
                    cases[0].yaml + "transmission_id_offset: " + std::to_string(fits + 1) + "\n");
      staged.clear();
      require(!last.rearm(staged), "a re-arm past the ID range was accepted");
      std::memcpy(&code, staged.data(), sizeof(code));
      require(code == StatusCode::work_limit, "the re-arm past the ID range is not work_limit");
      std::printf("offset INT64_MAX - 2M + 1: the first re-arm refused with work_limit\n");
    }
  }

  void refused(Models& models,
               const char* type,
               const std::string& name,
               const std::string& yaml,
               const std::string& expected) {
    ModelObject handle{};
    std::string message;
    const Status status = models.create(type, yaml, handle, message);
    if (is_ok(status)) destroy_model(handle);
    require(!is_ok(status), name + ": accepted");
    require(message.find(expected) != std::string::npos,
            name + ": message '" + message + "' lacks '" + expected + "'");
    std::printf("%s: refused (%s)\n", name.c_str(), message.c_str());
  }

  void refusals() {
    Models models;
    const char* type = "curf.simulation.timeline";
    const std::string pd = std::string(kPdCommon) +
                           "timing: {mode: fixed_prf, pulse_count: 4, start_time_s: 0.0, "
                           "prf_hz: 20000";
    const std::string fd = std::string(kFdCommon) +
                           "timing: {mode: fixed_prf, pulse_count: 4, start_time_s: 0.0, "
                           "prf_hz: 20000";
    const std::string exactly_one = "exactly one of transmission_ids and";
    refused(models,
            type,
            "PD both forms",
            pd + ", first_transmission_id: 1}\ntransmission_ids: [1, 2, 3, 4]\n",
            exactly_one);
    refused(models, type, "PD neither form", pd + "}\n", exactly_one);
    refused(models,
            type,
            "FD both forms",
            fd + ", first_transmission_id: 1}\ntransmission_ids: [1, 2, 3, 4]\n",
            exactly_one);
    refused(models, type, "FD neither form", fd + "}\n", exactly_one);
    refused(models,
            type,
            "zero first ID",
            pd + ", first_transmission_id: 0}\n",
            "first_transmission_id");
    refused(models,
            type,
            "negative first ID",
            fd + ", first_transmission_id: -3}\n",
            "first_transmission_id");
    const std::string near_max = std::to_string(std::numeric_limits<std::int64_t>::max() - 4);
    refused(models,
            type,
            "PD ID range overflow",
            pd + ", fill_count: 2, lookback_s: 1.0e-4, first_transmission_id: " + near_max + "}\n",
            "generated transmission IDs exceed the int64 range");
    refused(models,
            type,
            "FD ID range overflow",
            fd + ", first_transmission_id: " +
                std::to_string(std::numeric_limits<std::int64_t>::max() - 2) + "}\n",
            "generated transmission IDs exceed the int64 range");
    refused(models,
            type,
            "first ID with explicit pulse_times_s",
            pd + ", first_transmission_id: 1}\npulse_times_s: [0, 5.0e-5, 1.0e-4, 1.5e-4]\n",
            "explicit pulse_times_s are mutually exclusive");
    refused(models,
            type,
            "explicit times without the list",
            std::string(kPdCommon) + "pulse_times_s: [0, 5.0e-5, 1.0e-4, 1.5e-4]\n",
            "explicit pulse_times_s require the transmission_ids list");
    const std::string unique = "point transmission IDs must be unique";
    refused(models,
            type,
            "explicit duplicate IDs",
            std::string(kPdCommon) +
                "pulse_times_s: [0, 5.0e-5, 1.0e-4, 1.5e-4]\ntransmission_ids: [4, 2, 9, 2]\n",
            unique);
    refused(models, type, "PD duplicate IDs", pd + "}\ntransmission_ids: [7, 3, 5, 7]\n", unique);
    refused(models,
            type,
            "PD fill duplicate IDs",
            pd + ", fill_count: 1, lookback_s: 4.0e-5}\ntransmission_ids: [3, 1, 2, 3, 4]\n",
            unique);
    refused(models, type, "FD duplicate IDs", fd + "}\ntransmission_ids: [1, 2, 1, 4]\n", unique);

    // The near-maximum range that still fits is accepted.
    ModelObject handle{};
    std::string message;
    const std::string fits = std::to_string(std::numeric_limits<std::int64_t>::max() - 5);
    ok(models.create(
           type,
           pd + ", fill_count: 2, lookback_s: 1.0e-4, first_transmission_id: " + fits + "}\n",
           handle,
           message),
       "the last representable ID range: " + message);
    destroy_model(handle);
  }

  // The nominal receive reference: each timeline domain takes nominal_rx_jones, normalizes it
  // to unit length and reports it as authored; without it the description holds H, not
  // authored; a zero reference is refused.
  void nominal_jones() {
    Models models;
    const char* type = "curf.simulation.timeline";
    const std::string timing =
        "timing: {mode: fixed_prf, pulse_count: 4, start_time_s: 0.0, "
        "prf_hz: 20000, first_transmission_id: 1}\n";
    const std::string dechirped =
        "domain: dechirped\ncollection_id: 11\nfirst_window: 1\nepoch_gps_ns: "
        "1400000000000000000\ncarrier_hz: 7.7e10\npeak_power_w: 1.0\nreceiver_id: 1\n"
        "transmitter_id: 1\ntx_phase_ref_id: 1\nrx_phase_ref_id: 1\nsample_count: 64\n"
        "axis0: 1.0e-6\naxis_step: 2.5e-7\nfmcw: {first_ramp_id: 1, ramp_count: 4, "
        "interval_s: 5.0e-5}\n";
    const std::string authored = "nominal_rx_jones: [[3, 0], [0, -4]]\n";
    struct TimelineCase {
      const char* name;
      std::string params;
    };
    const std::vector<TimelineCase> domains = {{"fast_time", std::string(kPdCommon) + timing},
                                               {"fd_stepped", std::string(kFdCommon) + timing},
                                               {"dechirped", dechirped}};

    ModelObject waveform{};
    std::string message;
    ok(models.create("curf.simulation.waveform.fmcw",
                     "sweep: up\nslope_hz_per_s: 3.0e12\nramp_duration_s: 2.0e-5\n",
                     waveform,
                     message),
       "FMCW waveform: " + message);
    for (const TimelineCase& domain : domains) {
      for (const bool with_reference : {true, false}) {
        const std::string name =
            std::string(domain.name) + (with_reference ? " with" : " without") + " a reference";
        ModelObject handle{};
        ok(models.create(type, domain.params + (with_reference ? authored : ""), handle, message),
           name + ": " + message);
        TimelineDescription description{};
        Status status = success();
        if (domain.params == dechirped) {
          const ModelBinding bound{0, waveform.object};
          status = dynamic_cast<IModelBinder*>(handle.object)->bind(ModelBindings{&bound, 1});
        }
        if (is_ok(status)) status = dynamic_cast<ITimeline*>(handle.object)->describe(description);
        destroy_model(handle);
        ok(status, name);
        const std::array<c64, 2> expected = with_reference
                                                ? std::array<c64, 2>{c64{0.6F, 0}, c64{0, -0.8F}}
                                                : std::array<c64, 2>{c64{1, 0}, c64{0, 0}};
        require(description.nominal_rx_jones == expected &&
                    description.nominal_rx_jones_authored == with_reference,
                name + ": unexpected nominal receive reference");
        std::printf("%s: reference [%g%+gi, %g%+gi], authored %d\n",
                    name.c_str(),
                    description.nominal_rx_jones[0].real(),
                    description.nominal_rx_jones[0].imag(),
                    description.nominal_rx_jones[1].real(),
                    description.nominal_rx_jones[1].imag(),
                    static_cast<int>(description.nominal_rx_jones_authored));
      }
      refused(models,
              type,
              std::string(domain.name) + " zero reference",
              domain.params + "nominal_rx_jones: [[0, 0], [0, 0]]\n",
              "nominal receive Jones reference is zero");
      refused(models,
              type,
              std::string(domain.name) + " one-component reference",
              domain.params + "nominal_rx_jones: [[1, 0]]\n",
              "nominal_rx_jones");
    }
    destroy_model(waveform);
  }

  // dechirped_adc: a dechirped timeline's axis0 (the first ADC time after each ramp start)
  // has the schema minimum 0, which --validate and the model factory both apply: -1e-6 is
  // refused at $.axis0 and 0 is accepted. A fast-time timeline still accepts a negative axis0.
  // Binding the FMCW waveform (a 20 us ramp) refuses a last ADC sample at or after the ramp's
  // end: 64 samples 0.25 us apart from 4.5 us end at 20.25 us; from 4 us, at 19.75 us.
  void dechirped_adc() {
    Models models;
    const char* type = "curf.simulation.timeline";
    const std::string common =
        "domain: dechirped\ncollection_id: 11\nfirst_window: 1\nepoch_gps_ns: "
        "1400000000000000000\ncarrier_hz: 7.7e10\npeak_power_w: 1.0\nreceiver_id: 1\n"
        "transmitter_id: 1\ntx_phase_ref_id: 1\nrx_phase_ref_id: 1\nsample_count: 64\n"
        "axis_step: 2.5e-7\nfmcw: {first_ramp_id: 1, ramp_count: 4, interval_s: 5.0e-5}\n";
    refused(models, type, "dechirped axis0 -1e-6", common + "axis0: -1.0e-6\n", "$.axis0");

    std::string fast = kPdCommon;
    fast.replace(fast.find("axis0: 1.0e-6"), 13, "axis0: -1.0e-6");
    fast +=
        "timing: {mode: fixed_prf, pulse_count: 4, start_time_s: 0.0, prf_hz: 20000, "
        "first_transmission_id: 1}\n";
    for (const auto& [name, yaml] :
         {std::pair<std::string, std::string>{"dechirped axis0 0", common + "axis0: 0.0\n"},
          {"fast-time axis0 -1e-6", fast}}) {
      ModelObject handle{};
      std::string message;
      ok(models.create(type, yaml, handle, message), name + ": " + message);
      destroy_model(handle);
      std::printf("%s: accepted\n", name.c_str());
    }

    ModelObject waveform{};
    std::string message;
    ok(models.create("curf.simulation.waveform.fmcw",
                     "sweep: up\nslope_hz_per_s: 3.0e12\nramp_duration_s: 2.0e-5\n",
                     waveform,
                     message),
       "FMCW waveform: " + message);
    for (const auto& [axis0, accepted] : {std::pair{"4.5e-6", false}, std::pair{"4.0e-6", true}}) {
      const std::string name = std::string("dechirped axis0 ") + axis0 + " with 64 samples";
      ModelObject handle{};
      ok(models.create(type, common + "axis0: " + axis0 + "\n", handle, message),
         name + ": " + message);
      const ModelBinding bound{0, waveform.object};
      const Status status =
          dynamic_cast<IModelBinder*>(handle.object)->bind(ModelBindings{&bound, 1});
      destroy_model(handle);
      if (accepted) {
        ok(status, name);
        std::printf("%s: bound\n", name.c_str());
      } else {
        const std::string text = status.message ? status.message : "";
        require(!is_ok(status) && text.find("must end within the ramp") != std::string::npos,
                name + ": not refused for its ADC end ('" + text + "')");
        std::printf("%s: refused (%s)\n", name.c_str(), text.c_str());
      }
    }
    destroy_model(waveform);
  }

  void phase_error() {
    Models models;
    const char* type = "curf.simulation.receiver.phase_error";
    const std::string polynomial = "mode: polynomial\nquadratic_rad: 0.1\n";
    const std::string exactly_one = "exactly one of transmission_ids and first_transmission_id";
    refused(models,
            type,
            "phase both forms",
            polynomial +
                "transmission_ids: [1, 2]\nfirst_transmission_id: 1\n"
                "transmission_count: 2\n",
            exactly_one);
    refused(models, type, "phase neither form", polynomial, exactly_one);
    refused(models,
            type,
            "phase first ID without count",
            polynomial + "first_transmission_id: 1\n",
            "first_transmission_id and transmission_count go together");
    refused(models,
            type,
            "phase count without first ID",
            polynomial + "transmission_count: 4\n",
            "first_transmission_id and transmission_count go together");
    refused(models,
            type,
            "phase ID range overflow",
            polynomial + "first_transmission_id: " +
                std::to_string(std::numeric_limits<std::int64_t>::max() - 2) +
                "\ntransmission_count: 4\n",
            "generated transmission IDs exceed the int64 range");
    refused(models,
            type,
            "phase duplicate IDs",
            polynomial + "transmission_ids: [3, 1, 2, 1]\n",
            "receiver TX IDs must be distinct");
    refused(models,
            type,
            "phase table duplicate IDs",
            "mode: table\ntransmission_ids: [5, 5]\nphase_rad: [0, 0.1]\nsource_id: screen\n",
            "receiver TX IDs must be distinct");
    refused(models,
            type,
            "phase table generated IDs",
            "mode: table\nfirst_transmission_id: 1\ntransmission_count: 2\nphase_rad: [0, 0.1]\n"
            "source_id: screen\n",
            "first_transmission_id");

    for (const std::string& accepted :
         {polynomial + "first_transmission_id: 0\ntransmission_count: 65536\n",
          polynomial + "transmission_ids: [9, 4, 6]\n"}) {
      ModelObject handle{};
      std::string message;
      ok(models.create(type, accepted, handle, message), "phase error: " + message);
      destroy_model(handle);
    }
  }
}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc == 2 ? argv[1] : "";
  try {
    if (mode == "equivalence")
      equivalence();
    else if (mode == "refusals")
      refusals();
    else if (mode == "phase_error")
      phase_error();
    else if (mode == "nominal_jones")
      nominal_jones();
    else if (mode == "dechirped_adc")
      dechirped_adc();
    else if (mode == "id_offset")
      id_offset();
    else {
      std::fprintf(stderr,
                   "usage: %s equivalence|refusals|phase_error|nominal_jones|dechirped_adc|"
                   "id_offset\n",
                   argv[0]);
      return 2;
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
  std::printf("timeline_ids %s passed\n", mode.c_str());
  return 0;
}
