// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The film, bubble and foam fields (film_field.hpp): per-vessel checks at prepare, the
 * horizons and histories at the first reservation, the device state, the per-time launches of
 * sample() and grid(), and the "film_vessel" diagnostics.
 */
#include "film/film_field.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <curf/core/diagnostics.hpp>
#include <curf/simulation/environment/sea_surface/film_equation_of_state.hpp>
#include <curf_internal/device_scope.hpp>
#include <curf_internal/json.hpp>
#include <new>
#include <string>

#include "film/fade_horizon.hpp"
#include "film/film_history.hpp"

namespace curf::wake::film {
  namespace {
    constexpr double kInfinity = std::numeric_limits<double>::infinity();
    // The most track nodes probed on one side of the run span, so a huge reach cannot ask for
    // more; a track table this long would not fit in memory anyway.
    constexpr double kMaxProbeNodes = 1e7;
    // The representable times a cut window start may move up before it takes a full node.
    constexpr int kStartUlps = 64;

    // The track table node tabulate_track() starts at for a first time first_s, and the one it
    // ends at for a last time last_s (two nodes past each, film_history.cpp).
    double first_table_node(double first_s) { return std::floor(first_s / kTrackStep_s) - 2.0; }
    double last_table_node(double last_s) { return std::ceil(last_s / kTrackStep_s) + 2.0; }

    // The latest end at or before span_last_s + reach_s for the window after the run span whose
    // table nodes the track covers, given the table already ends at last_table_node(span_latest_s)
    // (span_latest_s >= span_last_s: the frozen epoch when past the span). The track is probed
    // node by node past that table, up to its first gap. A window end on a node minus two,
    // (M - 2) kTrackStep_s, is exact (the step is a power of two), so the table for it ends at M.
    Status window_after(const IKinematics& track,
                        Epoch epoch,
                        double span_last_s,
                        double span_latest_s,
                        double reach_s,
                        double& window_last_s) noexcept {
      const double target_s = span_last_s + reach_s;
      window_last_s = target_s;
      const double table_node = last_table_node(span_latest_s);
      const double needed_node = last_table_node(target_s);
      if (needed_node <= table_node) return success();
      const double probed = std::min(needed_node - table_node, kMaxProbeNodes);
      std::int64_t covered = 0;
      const Status status = covered_nodes(track,
                                          epoch,
                                          static_cast<std::int64_t>(table_node) + 1,
                                          +1,
                                          static_cast<std::int64_t>(probed),
                                          covered);
      if (!is_ok(status)) return status;
      const double last_covered = table_node + static_cast<double>(covered);
      if (last_covered < needed_node)
        window_last_s = std::max(span_last_s, (last_covered - 2.0) * kTrackStep_s);
      return success();
    }

    // The earliest start at or after span_first_s - reach_s for the window before the run span
    // whose history (the window's start minus history_s) the track covers, given the table
    // already starts at first_table_node(span_earliest_s - history_s). A start cut by the track
    // is the one whose table starts at the first covered node, checked through the same
    // expression tabulate_track() reads. The subtraction of the history rounds, so a candidate
    // that lands a node early moves up by representable times (a few ulps at most) until it
    // lands on that node, and a full node later only if that fails; so a larger reach never
    // starts later than a smaller one the track covers.
    Status window_before(const IKinematics& track,
                         Epoch epoch,
                         double span_first_s,
                         double span_earliest_s,
                         double history_s,
                         double reach_s,
                         double& window_first_s) noexcept {
      const double target_s = span_first_s - reach_s;
      window_first_s = target_s;
      const double table_node = first_table_node(span_earliest_s - history_s);
      const double needed_node = first_table_node(target_s - history_s);
      if (needed_node >= table_node) return success();
      const double probed = std::min(table_node - needed_node, kMaxProbeNodes);
      std::int64_t covered = 0;
      const Status status = covered_nodes(track,
                                          epoch,
                                          static_cast<std::int64_t>(table_node) - 1,
                                          -1,
                                          static_cast<std::int64_t>(probed),
                                          covered);
      if (!is_ok(status)) return status;
      const double first_covered = table_node - static_cast<double>(covered);
      if (first_covered > needed_node) {
        double start_s = (first_covered + 2.0) * kTrackStep_s + history_s;
        for (int ulp = 0; ulp < kStartUlps && first_table_node(start_s - history_s) < first_covered;
             ++ulp)
          start_s = std::nextafter(start_s, kInfinity);
        if (first_table_node(start_s - history_s) < first_covered)
          start_s = (first_covered + 3.0) * kTrackStep_s + history_s;
        window_first_s = std::min(span_first_s, start_s);
      }
      return success();
    }

    using internal::DeviceScope;
    using internal::json_number;

    // Bubbles older than tau_b ln(1 / kBubbleFloor) hold below this share of their source.
    constexpr double kBubbleFloor = 1e-6;

    // The foam's search age and reach: beyond them the coverage is below kFoamFloor.
    double foam_floor_log(double coverage) {
      return coverage > kFoamFloor ? std::log(coverage / kFoamFloor) : 0.0;
    }

    // One vessel's history in host memory.
    struct VesselHistory {
      TrackTable table;
      std::vector<IntervalParameters> intervals;
      SectionLayout layout;
      std::vector<FoamChunk> chunks;
      double film_horizon_s = 0.0;
      double bubble_horizon_s = 0.0;
      double foam_window_s = 0.0;
      double foam_reach_m = 0.0;
      double window_first_s = 0.0;  // the window the vessel's wake answers in
      double window_last_s = 0.0;
    };

    // A warning-level line for a vessel whose track cuts the margin the consumers asked for.
    void log_cut_margin(std::int64_t mesh_id,
                        double before_s,
                        double after_s,
                        double reach_before_s,
                        double reach_after_s) noexcept {
      try {
        char line[384];
        std::snprintf(line,
                      sizeof(line),
                      "curf.wake.vessels: the track of mesh id %lld covers %.3f s before and "
                      "%.3f s after the run span of the %.3f s and %.3f s its consumers sample "
                      "(time_before_s, time_after_s); its film, bubbles and foam are missing "
                      "outside that",
                      static_cast<long long>(mesh_id),
                      before_s,
                      after_s,
                      reach_before_s,
                      reach_after_s);
        log(LogLevel::warning, line);
      } catch (...) {  // NOLINT(bugprone-empty-catch): logging is best effort
      }
    }
  }  // namespace

  // The device copies of every vessel's history, the scratch of the group builds, and the
  // view the kernels read.
  struct FilmField::DeviceState {
    std::int32_t device = -1;
    std::vector<void*> allocations;
    FieldView view{};

    DeviceState() = default;
    DeviceState(const DeviceState&) = delete;
    DeviceState& operator=(const DeviceState&) = delete;
    ~DeviceState() {
      for (void* memory : allocations) cudaFree(memory);
    }

    template <typename T>
    Status allocate(std::size_t count, T*& pointer) {
      pointer = nullptr;
      if (count == 0) return success();
      void* memory = nullptr;
      const Status status = cuda_status(cudaMalloc(&memory, count * sizeof(T)));
      if (!is_ok(status)) return status;
      allocations.push_back(memory);
      pointer = static_cast<T*>(memory);
      return success();
    }

    // Copies on `stream`; the host values must live until the stream is synchronized.
    template <typename T>
    Status upload(const std::vector<T>& values, const T*& pointer, cudaStream_t stream) {
      T* memory = nullptr;
      Status status = allocate(values.size(), memory);
      pointer = memory;
      if (!is_ok(status) || memory == nullptr) return status;
      return cuda_status(cudaMemcpyAsync(memory,
                                         values.data(),
                                         values.size() * sizeof(T),
                                         cudaMemcpyHostToDevice,
                                         stream));
    }
  };

  FilmField::FilmField() = default;
  FilmField::~FilmField() = default;

  bool FilmField::active() const noexcept {
    return (options_.film || options_.bubbles || options_.foam) && !vessels_.empty();
  }

  Status FilmField::prepare(const FilmOptions& options,
                            const std::vector<FilmVessel>& vessels) noexcept {
    if (prepared_) return invalid("curf.wake.vessels film fields are already prepared");
    try {
      std::vector<VesselRules> rules;
      const bool on = options.film || options.bubbles || options.foam;
      for (const FilmVessel& vessel : vessels) {
        if (vessel.mesh == nullptr || vessel.track == nullptr)
          return invalid("curf.wake.vessels film fields need every vessel's mesh and track");
        HullSection hull;
        if (on) {
          const Status status = waterline_section(*vessel.mesh, hull);
          if (!is_ok(status)) return status;
        }
        rules.emplace_back(hull, vessel.overrides);
        // M_b0 has no published default: a vessel without it emits no bubbles. Y_s scales
        // M_b0, so a vessel that sets film_yield_mol_m2 must also set bubble_source_m.
        const VesselRules& vessel_rules = rules.back();
        if (on && vessel_rules.exchange_configured() && !vessel_rules.bubble_source_m()) {
          char line[256];
          std::snprintf(line,
                        sizeof(line),
                        "curf.wake.vessels: mesh id %lld sets film_yield_mol_m2 and needs "
                        "bubble_source_m (M_b0) in its vessels entry",
                        static_cast<long long>(vessel.mesh->mesh_label()));
          log(LogLevel::error, line);
          return invalid(
              "curf.wake.vessels: bubble_source_m (M_b0) is required for a vessel that sets "
              "film_yield_mol_m2; see the log for the mesh id");
        }
      }
      options_ = options;
      vessels_ = vessels;
      rules_ = std::move(rules);
      prepared_ = true;
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "curf.wake.vessels film prepare allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "curf.wake.vessels film prepare failed");
    }
  }

  bool FilmField::covers(double reach_before_s, double reach_after_s) const noexcept {
    if (!reserved_) return false;
    if (!active()) return true;
    return committed_.reach_before_s >= reach_before_s && committed_.reach_after_s >= reach_after_s;
  }

  void FilmField::discard_pending() noexcept {
    pending_ = State{};
    pending_ready_ = false;
  }

  Status FilmField::reserve(const RunSpan& span,
                            double reach_before_s,
                            double reach_after_s,
                            const FilmEnvironment& environment,
                            std::int32_t device,
                            cudaStream_t stream) noexcept {
    if (!prepared_) return invalid("curf.wake.vessels film fields need prepare first");
    if (covers(reach_before_s, reach_after_s)) return success();
    if (!active()) {
      pending_ = State{};
      pending_ready_ = true;
      return success();
    }
    try {
      const bool grids = options_.film || options_.bubbles;
      const double frozen_time =
          options_.frozen_epoch_gps_ns
              ? static_cast<double>(*options_.frozen_epoch_gps_ns - span.epoch.gps_ns) * 1e-9
              : 0.5 * (span.first_s + span.last_s);
      // Without the margin of the window (below), the times the histories must reach.
      const double span_earliest =
          options_.frozen ? std::min(span.first_s, frozen_time) : span.first_s;
      const double span_latest = options_.frozen ? std::max(span.last_s, frozen_time) : span.last_s;
      // The union of the vessels' windows: the fields' outer window.
      double outer_first_s = span.first_s;
      double outer_last_s = span.last_s;
      const double cap = options_.max_age_s.value_or(kInfinity);

      std::vector<VesselHistory> histories(vessels_.size());
      std::vector<FilmVesselRecord> records(vessels_.size());
      double largest = 0.0;
      for (std::size_t index = 0; index < vessels_.size(); ++index) {
        const FilmVessel& vessel = vessels_[index];
        const VesselRules& rules = rules_[index];
        const std::int64_t mesh_id = vessel.mesh->mesh_label();
        const double stern_x = rules.hull().stern_x_m;

        // U_D and the fade age T_D from the run span alone.
        TrackTable span_table;
        Status status = tabulate_track(*vessel.track,
                                       mesh_id,
                                       span.epoch,
                                       span.first_s,
                                       span.last_s,
                                       stern_x,
                                       environment.current_mps,
                                       span_table);
        if (!is_ok(status)) return status;
        const double speed = mean_speed_mps(span_table, span.first_s, span.last_s);
        const Width width = rules.width(speed);
        const Contents contents = rules.contents_at(speed);
        const double fade =
            fade_age_s(width, contents, environment.wind_speed_mps, options_.fade_threshold_db);

        // Each field's own history: T_D bounds the film alone; the bubbles keep theirs until
        // they fall below kBubbleFloor of their source, the foam until its floor.
        const double film_horizon = std::min(cap, fade);
        if (options_.film && !std::isfinite(film_horizon))
          return invalid(
              "curf.wake.vessels: the film never fades (fade_threshold_db 0, or a base sea "
              "without wind), so the history needs max_age_s");
        const double bubble_horizon =
            options_.bubbles ? std::min(cap, -rules.bubble_lifetime_s() * std::log(kBubbleFloor))
                             : 0.0;
        const double coverage = rules.foam_coverage();
        const double longest_foam_lifetime =
            rules.foam_lifetime_follows_speed() ? kFoamLifetimeCap_s : rules.foam_lifetime_s(0.0);
        const double foam_bound =
            options_.foam ? std::min(cap, longest_foam_lifetime * foam_floor_log(coverage)) : 0.0;
        const double grid_horizon = std::max(options_.film ? film_horizon : 0.0, bubble_horizon);
        const double history = std::max(grid_horizon, foam_bound);

        // The window this vessel's history serves: the run span widened by the consumers'
        // reach as far as its track covers the table nodes (window_before, window_after).
        double window_first = span.first_s;
        double window_last = span.last_s;
        status = window_before(*vessel.track,
                               span.epoch,
                               span.first_s,
                               span_earliest,
                               history,
                               reach_before_s,
                               window_first);
        if (is_ok(status))
          status = window_after(*vessel.track,
                                span.epoch,
                                span.last_s,
                                span_latest,
                                reach_after_s,
                                window_last);
        if (!is_ok(status)) return status;
        if (window_first > span.first_s - reach_before_s ||
            window_last < span.last_s + reach_after_s)
          log_cut_margin(mesh_id,
                         span.first_s - window_first,
                         window_last - span.last_s,
                         reach_before_s,
                         reach_after_s);
        outer_first_s = std::min(outer_first_s, window_first);
        outer_last_s = std::max(outer_last_s, window_last);
        const double earliest = std::min(window_first, span_earliest);
        const double latest = std::max(window_last, span_latest);

        VesselHistory& vessel_history = histories[index];
        vessel_history.window_first_s = window_first;
        vessel_history.window_last_s = window_last;
        status = tabulate_track(*vessel.track,
                                mesh_id,
                                span.epoch,
                                earliest - history,
                                latest,
                                stern_x,
                                environment.current_mps,
                                vessel_history.table);
        if (!is_ok(status)) return status;
        vessel_history.intervals = interval_parameters(rules, vessel_history.table);
        vessel_history.film_horizon_s = film_horizon;
        vessel_history.bubble_horizon_s = bubble_horizon;

        FilmVesselRecord& record = records[index];
        if (grids) {
          const double split =
              options_.film && options_.bubbles ? std::min(film_horizon, bubble_horizon) : 0.0;
          status = lay_out_sections(vessel_history.table,
                                    vessel_history.intervals,
                                    width.sigma0_m,
                                    grid_horizon,
                                    split,
                                    earliest,
                                    latest,
                                    vessel_history.layout);
          if (!is_ok(status)) return status;
          const double share_horizon = options_.film ? film_horizon : grid_horizon;
          record.fallback_share = fallback_share(vessel_history.table,
                                                 vessel_history.intervals,
                                                 vessel_history.layout,
                                                 width.sigma0_m,
                                                 span.last_s,
                                                 share_horizon);
          record.grid_fallback_share = grid_fallback_share(vessel_history.table,
                                                           vessel_history.layout,
                                                           span.last_s,
                                                           share_horizon);
        } else {
          vessel_history.layout.ages_s.assign(1, 0.0);
        }
        if (options_.foam) {
          double longest = 0.0;
          for (std::size_t interval = 0; interval < vessel_history.intervals.size(); ++interval)
            if (vessel_history.table.arc_m[interval + 1] > vessel_history.table.arc_m[interval])
              longest = std::max(longest, vessel_history.intervals[interval].foam_lifetime_s);
          vessel_history.foam_window_s = std::min(foam_bound, longest * foam_floor_log(coverage));
          vessel_history.foam_reach_m =
              rules.foam_width_m() * std::sqrt(2.0 * foam_floor_log(coverage));
          vessel_history.chunks = foam_chunks(vessel_history.table);
        }

        record.mesh_id = mesh_id;
        record.speed_mps = speed;
        record.hull = rules.hull();
        record.width = width;
        record.contents = contents;
        record.bubble_source_given = rules.bubble_source_m().has_value();
        record.foam_coverage = coverage;
        record.foam_width_m = rules.foam_width_m();
        record.foam_lifetime_s = rules.foam_lifetime_s(speed);
        record.peak_film_coverage =
            peak_centerline(width, contents).value / sea_surface::kFilmSaturationExcess_mol_m2;
        record.fade_age_s = fade;
        record.horizon_s = film_horizon;
        record.bubble_horizon_s = bubble_horizon;
        record.foam_window_s = vessel_history.foam_window_s;
        record.wind_speed_mps = environment.wind_speed_mps;
        record.current_mps[0] = environment.current_mps[0];
        record.current_mps[1] = environment.current_mps[1];
        largest = std::max(largest, history);
      }

      // The device copies: every vessel's arrays concatenated, with per-vessel offsets. The
      // host arrays live until the stream is synchronized below, also on failure.
      DeviceScope scope;
      Status status = scope.enter(device);
      if (!is_ok(status)) return status;
      auto state = std::make_unique<DeviceState>();
      state->device = device;
      std::vector<VesselView> views(vessels_.size());
      std::vector<GroupLayout> groups;
      std::vector<double> ages;
      std::int64_t sections = 0, nodes = 0;
      for (std::size_t index = 0; index < vessels_.size() && is_ok(status); ++index) {
        const VesselHistory& vessel_history = histories[index];
        const TrackTable& table = vessel_history.table;
        VesselView& view = views[index];
        TrackView& track = view.track;
        status = state->upload(table.stern_m, track.stern_m, stream);
        if (is_ok(status))
          status = state->upload(table.stern_rate_mps, track.stern_rate_mps, stream);
        if (is_ok(status)) status = state->upload(table.origin_m, track.origin_m, stream);
        if (is_ok(status))
          status = state->upload(table.origin_rate_mps, track.origin_rate_mps, stream);
        if (is_ok(status)) status = state->upload(table.heading_rad, track.heading_rad, stream);
        if (is_ok(status))
          status = state->upload(table.heading_rate_rad_s, track.heading_rate_rad_s, stream);
        if (is_ok(status)) status = state->upload(table.arc_m, track.arc_m, stream);
        if (is_ok(status)) status = state->upload(table.radius_m, track.radius_m, stream);
        if (is_ok(status))
          status = state->upload(vessel_history.intervals, track.intervals, stream);
        if (is_ok(status)) status = state->upload(vessel_history.chunks, view.foam_chunks, stream);
        track.first_time_s = table.first_time_s;
        track.step_s = kTrackStep_s;
        track.node_count = static_cast<std::int32_t>(table.node_count());

        const VesselRules& rules = rules_[index];
        view.sigma0_m = records[index].width.sigma0_m;
        view.film_lifetime_s = rules.film_lifetime_s();
        view.bubble_lifetime_s = rules.bubble_lifetime_s();
        view.bubble_source_m = rules.bubble_source_m().value_or(0.0);
        view.foam_coverage = rules.foam_coverage();
        view.foam_width_m = rules.foam_width_m();
        view.film_horizon_s = vessel_history.film_horizon_s;
        view.bubble_horizon_s = vessel_history.bubble_horizon_s;
        view.foam_window_s = vessel_history.foam_window_s;
        view.foam_reach_m = vessel_history.foam_reach_m;
        view.foam_chunk_count = static_cast<std::int32_t>(vessel_history.chunks.size());
        view.window_first_s = vessel_history.window_first_s;
        view.window_last_s = vessel_history.window_last_s;
        view.group_begin = static_cast<std::int32_t>(groups.size());
        view.group_count = static_cast<std::int32_t>(vessel_history.layout.groups.size());

        const auto age_offset = static_cast<std::int32_t>(ages.size());
        for (GroupLayout group : vessel_history.layout.groups) {
          group.vessel = static_cast<std::int32_t>(index);
          group.first_section += static_cast<std::int32_t>(sections);
          group.first_age += age_offset;
          group.node_offset += nodes;
          groups.push_back(group);
        }
        ages.insert(ages.end(),
                    vessel_history.layout.ages_s.begin(),
                    vessel_history.layout.ages_s.end());
        sections += static_cast<std::int64_t>(vessel_history.layout.ages_s.size()) - 1;
        nodes += vessel_history.layout.node_count;
      }

      FieldView& view = state->view;
      if (is_ok(status)) status = state->upload(views, view.vessels, stream);
      if (is_ok(status)) status = state->upload(groups, view.groups, stream);
      if (is_ok(status)) status = state->upload(ages, view.ages_s, stream);
      if (is_ok(status)) status = state->allocate(groups.size(), view.tiles);
      if (is_ok(status))
        status = state->allocate(static_cast<std::size_t>(sections), view.sections);
      if (is_ok(status)) status = state->allocate(2 * static_cast<std::size_t>(nodes), view.nodes);
      view.vessel_count = static_cast<std::int32_t>(views.size());
      view.group_count = static_cast<std::int32_t>(groups.size());
      view.current_mps[0] = environment.current_mps[0];
      view.current_mps[1] = environment.current_mps[1];
      // The window the fields answer in, NaN outside: the union of the vessels' windows.
      view.run_first_s = outer_first_s;
      view.run_last_s = outer_last_s;
      view.frozen = options_.frozen;
      view.frozen_time_s = frozen_time;
      view.grids = grids;
      view.foam = options_.foam;

      // Frozen evaluation builds the groups once, at the frozen epoch.
      if (is_ok(status) && options_.frozen && grids)
        status = launch_build(view, nullptr, 0, 0.0, frozen_time, stream);
      const Status synchronized = cuda_status(cudaStreamSynchronize(stream));
      if (is_ok(status)) status = synchronized;
      if (!is_ok(status)) return status;

      pending_.device = std::move(state);
      pending_.records = std::move(records);
      pending_.largest_horizon_s = largest;
      pending_.reach_before_s = reach_before_s;
      pending_.reach_after_s = reach_after_s;
      pending_ready_ = true;
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "curf.wake.vessels film reserve allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "curf.wake.vessels film reserve failed");
    }
  }

  void FilmField::commit() noexcept {
    if (!pending_ready_) return;
    committed_ = std::move(pending_);
    pending_ = State{};
    pending_ready_ = false;
    reserved_ = true;
  }

  double FilmField::largest_horizon_s() const noexcept {
    return pending_ready_ ? pending_.largest_horizon_s : committed_.largest_horizon_s;
  }

  void FilmField::log_vessels() const noexcept {
    try {
      for (const FilmVesselRecord& record : committed_.records) {
        const std::string bubble_source =
            record.bubble_source_given ? json_number(record.contents.bubble_source_m) : "null";
        log(LogLevel::info,
            R"(curf.wake.vessels diagnostics {"event":"film_vessel","mesh_id":)" +
                std::to_string(record.mesh_id) + ",\"speed_mps\":" + json_number(record.speed_mps) +
                ",\"length_m\":" + json_number(record.hull.length_m) +
                ",\"beam_m\":" + json_number(record.hull.beam_m) +
                ",\"stern_x_m\":" + json_number(record.hull.stern_x_m) +
                ",\"initial_width_m\":" + json_number(record.width.sigma0_m) +
                ",\"diffusivity_m2_s\":" + json_number(record.width.diffusivity_m2_s) +
                ",\"entrainment_m_s\":" + json_number(record.width.entrainment_m_s) +
                ",\"film_source_mol_m\":" + json_number(record.contents.film_source_mol_m) +
                ",\"film_exchange_mol_m\":" + json_number(record.contents.film_exchange_mol_m) +
                ",\"film_lifetime_s\":" + json_number(record.contents.film_lifetime_s) +
                ",\"bubble_source_m\":" + bubble_source +
                ",\"bubble_lifetime_s\":" + json_number(record.contents.bubble_lifetime_s) +
                ",\"foam_coverage\":" + json_number(record.foam_coverage) +
                ",\"foam_width_m\":" + json_number(record.foam_width_m) +
                ",\"foam_lifetime_s\":" + json_number(record.foam_lifetime_s) +
                ",\"peak_film_x\":" + json_number(record.peak_film_coverage) +
                ",\"T_D_s\":" + json_number(record.fade_age_s) +
                ",\"film_max_age_s\":" + json_number(record.horizon_s) +
                ",\"bubble_max_age_s\":" + json_number(record.bubble_horizon_s) +
                ",\"foam_max_age_s\":" + json_number(record.foam_window_s) +
                ",\"u10_mps\":" + json_number(record.wind_speed_mps) + ",\"current_mps\":[" +
                json_number(record.current_mps[0]) + "," + json_number(record.current_mps[1]) +
                "],\"chart_fallback_fraction\":" + json_number(record.fallback_share) +
                ",\"grid_fallback_fraction\":" + json_number(record.grid_fallback_share) + "}");
      }
    } catch (...) {  // NOLINT(bugprone-empty-catch): logging is best effort
    }
  }

  Status FilmField::evaluate(const SampleInput& input,
                             const OutputColumns& columns,
                             float* out,
                             cudaStream_t stream) const noexcept {
    if (!active()) return success();
    if (!reserved_ || committed_.device == nullptr)
      return invalid("curf.wake.vessels film fields need reserve_samples first");
    FieldView view = committed_.device->view;
    view.grids = view.grids && (columns.film >= 0 || columns.bubbles >= 0);
    view.foam = view.foam && columns.foam >= 0;
    if (!view.grids && !view.foam) return success();
    for (std::int32_t time = 0; time < input.time_count; ++time) {
      if (view.grids && !view.frozen) {
        const Status status =
            launch_build(view, input.times_s, time, input.time_offset_s, 0.0, stream);
        if (!is_ok(status)) return status;
      }
      const Status status = launch_sample(view, input, time, columns, out, stream);
      if (!is_ok(status)) return status;
    }
    return success();
  }

  Status FilmField::evaluate_grid(EnvField field,
                                  const GridSpec& grid,
                                  double time_s,
                                  float* out,
                                  cudaStream_t stream) const noexcept {
    const std::size_t cells = static_cast<std::size_t>(grid.nx) * static_cast<std::size_t>(grid.ny);
    std::int32_t column = -1;
    bool enabled = false;
    if (field == kEnvFilmElasticity) {
      column = 0;
      enabled = options_.film;
    } else if (field == kEnvBubbleFraction) {
      column = 1;
      enabled = options_.bubbles;
    } else if (field == kEnvFoamCoverage) {
      column = 2;
      enabled = options_.foam;
    } else {
      return invalid("curf.wake.vessels film grid field must be a film, bubble or foam field");
    }
    if (!enabled || !active())
      return cuda_status(cudaMemsetAsync(out, 0, cells * sizeof(float), stream));
    if (!reserved_ || committed_.device == nullptr)
      return invalid(
          "curf.wake.vessels grid of a film, bubble or foam field needs reserve_samples first");

    FieldView view = committed_.device->view;
    view.grids = view.grids && column < 2;
    view.foam = view.foam && column == 2;
    if (view.grids && !view.frozen) {
      const Status status = launch_build(view, nullptr, 0, 0.0, time_s, stream);
      if (!is_ok(status)) return status;
    }
    return launch_grid(view, grid, time_s, column, out, stream);
  }

}  // namespace curf::wake::film
