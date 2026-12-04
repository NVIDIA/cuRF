// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Builds collection timing and the transmit history.
 *
 * Timeline takes explicit pulse times or generates them: fixed-PRF or
 * staggered PD (with optional jitter and fill pulses), fixed-PRF stepped FD,
 * or FMCW ramps whose support and laws come from the bound FMCW waveform.
 * Generated PD and FD timing take their transmission IDs as a list or as the
 * rule of timing.first_transmission_id, which gives the same rows. It
 * answers every ITimeline query (description, windows, transmissions and the
 * transmit history). Times are compared as exact physical instants so a large
 * GPS epoch never rounds two pulses together.
 */
#include <algorithm>
#include <bit>
#include <curf/simulation/radio/fmcw_phase.cuh>

#include "common/models.hpp"
#include "radio/ddm_code.hpp"

namespace curf::scene::detail {
  // Each time must be strictly later than the previous one as an exact
  // physical instant, not just as a rounded double near a large epoch.
  std::size_t fixed_times(Epoch epoch,
                          const Params& timing,
                          std::vector<double>& times,
                          double& terminal_s) {
    require(equal(text(get(timing, "mode")), "fixed_prf"),
            "generated FD/path timing requires fixed_prf");
    const std::int64_t pulse_count = integer(get(timing, "pulse_count"));
    require(pulse_count >= 1 && pulse_count <= std::numeric_limits<std::int32_t>::max(),
            "generated FD/path pulse count exceeds its index representation");
    times.resize(static_cast<std::size_t>(pulse_count));

    const double start_s = number(get(timing, "start_time_s"));
    const double prf_hz = number(get(timing, "prf_hz"));
    require(prf_hz > 0, "generated FD/path PRF must be positive");
    const double pri_s = 1 / prf_hz;
    require(std::isfinite(pri_s) && pri_s > 0, "generated FD/path PRI must be positive and finite");

    double previous_s = 0;
    for (std::int64_t i = 0; i <= pulse_count; ++i) {
      const double time_s = start_s + static_cast<double>(i) * pri_s;
      require(std::isfinite(time_s) && ((i == 0) || time_s > previous_s),
              "generated FD/path times must be finite and increase strictly");
      MotionInstant physical{};
      require(is_ok(motion_instant(epoch, time_s, physical)),
              "generated FD/path physical time exceeds Epoch range");
      if (i < pulse_count)
        times[i] = time_s;
      else
        terminal_s = time_s;
      previous_s = time_s;
    }
    return static_cast<std::size_t>(pulse_count);
  }

  namespace {
    // The PD jitter key of one collection: (seed, namespace, collection ID).
    RngKey pd_jitter_key(std::uint64_t seed, std::uint64_t collection_id) noexcept {
      constexpr std::uint64_t jitter_namespace = 0x4328e02f27d4d01eULL;
      return rng::make_key(seed, jitter_namespace, collection_id);
    }

    // A PD pulse time: its nominal time plus uniform jitter in [-bound, bound]
    // from one 32-bit draw keyed by its transmission ID. False for an invalid ID.
    bool pd_jittered_time(const RngKey& key,
                          std::int64_t id,
                          double nominal_s,
                          double bound_s,
                          double& time_s) noexcept {
      std::uint32_t word = 0;
      if (!rng::raw(key, {id, 0, 0}, word)) return false;
      const double jitter_s = (2.0 * (static_cast<double>(word) * 0x1p-32) - 1.0) * bound_s;
      time_s = nominal_s + jitter_s;
      return true;
    }

    // Size the history tables for `history_rows` rows and the window tables
    // for sampling.window_count windows.
    void resize_history(Timeline& timeline, std::int32_t history_rows) {
      Sampling& sampling = timeline.sampling;
      timeline.history_count = history_rows;
      sampling.window_times_s.resize(sampling.window_count);
      sampling.transmission_ids.resize(sampling.window_count);
      timeline.history_ids.resize(history_rows);
      timeline.history_times.resize(history_rows);
      timeline.window_edges.resize(static_cast<std::size_t>(sampling.window_count) + 1);
    }

    // Record history row `row` and, once past the fill rows, its window.
    void set_history_row(Timeline& timeline, std::int32_t row, std::int64_t id, double time_s) {
      Sampling& sampling = timeline.sampling;
      timeline.history_ids[row] = id;
      timeline.history_times[row] = time_s;
      if (row >= timeline.fill_count) {
        const auto window = static_cast<std::size_t>(row - timeline.fill_count);
        sampling.window_times_s[window] = timeline.window_edges[window] = time_s;
        sampling.transmission_ids[window] = id;
      }
    }

    // Close the history with the end of the last window.
    void finish_history(Timeline& timeline, double end_s) {
      Sampling& sampling = timeline.sampling;
      timeline.window_edges[sampling.window_count] = end_s;
      timeline.generated_timing = true;
    }

    // An authored transmission ID list of `count` positive, distinct IDs.
    std::vector<std::int64_t> listed_ids(const Params& value, std::size_t count) {
      const ParamList values = list(value, count, count);
      std::vector<std::int64_t> ids(count);
      for (std::size_t i = 0; i < count; ++i) {
        ids[i] = integer(values.data[i]);
        require(ids[i] > 0, "positive transmission IDs required");
      }
      require_distinct(ids, "point transmission IDs must be unique");
      return ids;
    }

    // Transmission IDs of generated history rows in time order (fills first):
    // the authored transmission_ids list, or the rule of
    // timing.first_transmission_id F, under which window k is F + k and fill
    // row r is F + windows + r (the fills follow the largest receive ID).
    // Generated IDs are distinct by construction.
    std::vector<std::int64_t> history_transmission_ids(const Params& params,
                                                       const Params& timing,
                                                       std::int32_t windows,
                                                       std::int32_t fills) {
      const Params* listed = find(params, "transmission_ids");
      const Params* first = find(timing, "first_transmission_id");
      require((listed == nullptr) != (first == nullptr),
              "generated timing takes exactly one of transmission_ids and "
              "timing.first_transmission_id");
      const std::size_t rows = static_cast<std::size_t>(windows) + static_cast<std::size_t>(fills);
      if (listed) return listed_ids(*listed, rows);

      const std::int64_t id = integer(*first);
      require(id > 0, "positive transmission IDs required");
      require_id_range(id, static_cast<std::int64_t>(rows));
      std::vector<std::int64_t> ids(rows);
      for (std::int32_t row = 0; row < fills; ++row) ids[row] = id + windows + row;
      for (std::int32_t window = 0; window < windows; ++window) ids[fills + window] = id + window;
      return ids;
    }

    // Add transmission_id_offset to the authored transmission IDs `ids`.
    void offset_ids(std::vector<std::int64_t>& ids, std::int64_t offset) {
      if (!offset) return;
      const std::int64_t largest = *std::max_element(ids.begin(), ids.end());
      require(largest <= std::numeric_limits<std::int64_t>::max() - offset,
              "timeline transmission_id_offset makes the transmission IDs overflow");
      for (std::int64_t& id : ids) id += offset;
    }

    // Stepped-FD SAR: fixed-PRF pulses with authored or generated
    // transmission IDs and no fill pulses.
    void generated_fd_times(Timeline& timeline, const Params& timing, const Params& params) {
      Sampling& sampling = timeline.sampling;
      require(find(params, "pulse_times_s") == nullptr,
              "FD timing and explicit pulse_times_s are mutually exclusive");
      double terminal_s = 0;
      std::vector<double> times;
      sampling.window_count =
          static_cast<std::int32_t>(fixed_times(sampling.epoch, timing, times, terminal_s));
      resize_history(timeline, sampling.window_count);

      const std::vector<std::int64_t> ids =
          history_transmission_ids(params, timing, sampling.window_count, 0);
      for (std::int32_t row = 0; row < sampling.window_count; ++row)
        set_history_row(timeline, row, ids[row], times[row]);
      finish_history(timeline, terminal_s);
    }

    // FMCW: read the authored ramp schedule. The ramps are placed in
    // generated_fmcw_times once the bound waveform gives their support.
    void read_fmcw(Timeline& timeline, const Params& fmcw) {
      radio::FmcwScheduleSpec& spec = timeline.fmcw.spec;
      spec.origin_s = real(fmcw, "origin_s", 0);
      spec.first_ramp_id = integer(get(fmcw, "first_ramp_id"));
      spec.ramp_count = integer(get(fmcw, "ramp_count"));
      spec.interval_s = real(fmcw, "interval_s", 0);
      spec.has_sweep_interval = find(fmcw, "sweep_interval_s") != nullptr;
      spec.sweep_interval_s = real(fmcw, "sweep_interval_s", 0);
      timeline.fmcw.history_ramps = integer(fmcw, "history_ramps", 0);
      require(timeline.fmcw.history_ramps >= 0, "FMCW history ramps must be nonnegative");
      require(spec.ramp_count >= 1 && spec.first_ramp_id <= INT64_MAX - spec.ramp_count,
              "FMCW ramp ID range is not representable");
      const std::int64_t end_ramp = spec.first_ramp_id + spec.ramp_count;
      if (const Params* ddm = find(fmcw, "ddm")) {
        require(!find(fmcw, "tx_sequence"), "FMCW DDM and tx_sequence are mutually exclusive");
        FmcwRamps& ramps = timeline.fmcw;
        ramps.ddm_transmitters = static_cast<std::int32_t>(integer(get(*ddm, "num_tx")));
        require(ramps.ddm_transmitters >= 1 && ramps.ddm_transmitters <= 64,
                "FMCW DDM needs 1 to 64 transmitters");
        const auto load = [&](const char* key, std::vector<double>& values) {
          if (const Params* entry = find(*ddm, key)) {
            const ParamList items = entry->value.list;
            values.reserve(items.size);
            for (std::size_t i = 0; i < items.size; ++i) values.push_back(number(items.data[i]));
          }
        };
        load("doppler_offsets", ramps.ddm_offsets);
        load("initial_phase_rad", ramps.ddm_initial_phase_rad);
        load("phase_codes_rad", ramps.ddm_phase_codes_rad);
        require(end_ramp <= INT64_MAX / ramps.ddm_transmitters,
                "DDM transmission ID range is not representable");
        require(spec.ramp_count <= INT32_MAX / ramps.ddm_transmitters,
                "DDM dwell exceeds the source-row representation");
      }
      require(spec.ramp_count >= 1 && spec.first_ramp_id <= INT64_MAX - spec.ramp_count &&
                  timeline.sampling.first_window >= spec.first_ramp_id &&
                  timeline.sampling.first_window < end_ramp,
              "FMCW first window is outside the declared ramps");
      require(end_ramp - timeline.sampling.first_window <= INT32_MAX,
              "FMCW ramp count exceeds the source-row representation");
      timeline.sampling.window_count =
          static_cast<std::int32_t>(end_ramp - timeline.sampling.first_window);

      // Time-division transmit antennas: the sequence repeats over the ramps,
      // counted from first_ramp_id, and the collection ends on a whole
      // repetition so every antenna transmits equally often.
      if (const Params* sequence = find(fmcw, "tx_sequence")) {
        const ParamList& entries = sequence->value.list;
        timeline.fmcw.tx_sequence.resize(entries.size);
        for (std::size_t i = 0; i < entries.size; ++i)
          timeline.fmcw.tx_sequence[i] = static_cast<std::uint32_t>(integer(entries.data[i]));
      }
      require(spec.ramp_count % static_cast<std::int64_t>(timeline.fmcw.tx_sequence.size()) == 0,
              "FMCW ramp_count must be a whole number of repetitions of fmcw.tx_sequence");
    }

    // Read the PD PRI pattern: one interval for fixed PRF, or a repeating
    // staggered pattern of up to 64 intervals.
    std::size_t read_pri_pattern(const Params& timing,
                                 bool fixed_prf,
                                 std::array<double, 64>& pattern) {
      std::size_t length = 0;
      if (fixed_prf) {
        require(find(timing, "pri_pattern_s") == nullptr, "fixed PRF forbids a PRI pattern");
        const double prf_hz = number(get(timing, "prf_hz"));
        require(prf_hz > 0, "PD PRF must be positive");
        pattern[0] = 1 / prf_hz;
        length = 1;
      } else {
        require(find(timing, "prf_hz") == nullptr, "staggered PRI forbids PRF");
        const ParamList values = list(get(timing, "pri_pattern_s"), 1, pattern.size());
        length = values.size;
        for (std::size_t i = 0; i < length; ++i) pattern[i] = number(values.data[i]);
      }
      for (std::size_t i = 0; i < length; ++i)
        require(std::isfinite(pattern[i]) && pattern[i] > 0, "PD PRI must be positive and finite");
      return length;
    }

    // PD: `pulse_count` receive pulses preceded by `fill_count` fill pulses.
    // Nominal times follow the PRI pattern from start_time_s (pattern index
    // zero is the interval after receive pulse zero). Optional jitter in
    // [-bound, bound] is drawn from a key of (seed, collection, transmission
    // ID), so splitting the run into blocks never changes a pulse time. The
    // last window ends at the next unjittered nominal time.
    void generated_pd_times(Timeline& timeline, const Params& timing, const Params& params) {
      Sampling& sampling = timeline.sampling;
      require(sampling.domain == Domain::fast_time, "generated PD timing requires fast_time");
      require(find(params, "pulse_times_s") == nullptr,
              "PD timing and explicit pulse_times_s are mutually exclusive");

      const std::int64_t pulse_count = integer(get(timing, "pulse_count"));
      const std::int64_t fills = integer(timing, "fill_count", 0);
      require(pulse_count >= 1 && pulse_count <= INT32_MAX && fills >= 0 &&
                  fills <= INT32_MAX - pulse_count,
              "PD pulse plus fill count exceeds the source-row representation");
      require(static_cast<std::uint64_t>(pulse_count + fills) < std::vector<double>{}.max_size() &&
                  static_cast<std::uint64_t>(pulse_count + fills) <
                      std::numeric_limits<std::size_t>::max(),
              "PD generated timing storage count is not representable");
      sampling.window_count = static_cast<std::int32_t>(pulse_count);
      timeline.fill_count = static_cast<std::int32_t>(fills);
      resize_history(timeline, static_cast<std::int32_t>(pulse_count + fills));

      timeline.lookback_s = real(timing, "lookback_s", 0);
      const double jitter_bound_s = real(timing, "jitter_bound_s", 0);
      const std::int64_t jitter_seed = integer(timing, "jitter_seed", 0);
      require(timeline.lookback_s >= 0 && jitter_bound_s >= 0 && jitter_seed >= 0,
              "PD look-back, jitter bound and seed must be nonnegative");
      require((fills == 0) || timeline.lookback_s > 0,
              "PD fill pulses require positive timing.lookback_s");

      const ParamString mode = text(get(timing, "mode"));
      const bool fixed_prf = equal(mode, "fixed_prf");
      if (!fixed_prf) require(equal(mode, "staggered_pri"), "unknown PD timing mode");
      std::array<double, 64> pattern{};
      const std::size_t length = read_pri_pattern(timing, fixed_prf, pattern);

      // Jitter below half the shortest PRI keeps neighboring pulses in order.
      double shortest_pri_s = std::numeric_limits<double>::infinity();
      for (std::size_t i = 0; i < length; ++i)
        shortest_pri_s = std::min(shortest_pri_s, pattern[i]);
      require(jitter_bound_s == 0 || jitter_bound_s < shortest_pri_s / 2,
              "PD jitter requires twice its bound to be less than every PRI");

      std::vector<std::int64_t> ids =
          history_transmission_ids(params, timing, sampling.window_count, timeline.fill_count);
      offset_ids(ids, timeline.id_offset);

      // nominal[fills] is receive pulse zero; earlier entries are fills and
      // the final entry is the end of the last window.
      const double start_s = number(get(timing, "start_time_s"));
      std::vector<double> nominal(static_cast<std::size_t>(timeline.history_count) + 1);
      nominal[fills] = start_s;
      // read_pri_pattern returns at least one entry: list() rejects an empty pattern.
      // NOLINTBEGIN(clang-analyzer-core.DivideZero)
      for (std::int64_t i = 0; i < pulse_count; ++i)
        nominal[fills + i + 1] = fixed_prf ? start_s + static_cast<double>(i + 1) * pattern[0]
                                           : nominal[fills + i] + pattern[i % length];
      // NOLINTEND(clang-analyzer-core.DivideZero)
      for (std::int64_t i = -1; i >= -fills; --i) {
        const auto pattern_length = static_cast<std::int64_t>(length);
        const std::int64_t pattern_index = (i % pattern_length + pattern_length) % pattern_length;
        nominal[fills + i] = fixed_prf ? start_s + static_cast<double>(i) * pattern[0]
                                       : nominal[fills + i + 1] - pattern[pattern_index];
      }

      timeline.pd_jitter_seed = static_cast<std::uint64_t>(jitter_seed);
      timeline.pd_jitter_bound_s = jitter_bound_s;
      const RngKey key = pd_jitter_key(timeline.pd_jitter_seed, sampling.collection_id);
      for (std::int32_t row = 0; row < timeline.history_count; ++row) {
        const std::int64_t id = ids[row];
        double time_s = 0;
        require(pd_jittered_time(key, id, nominal[row], jitter_bound_s, time_s),
                "PD jitter identity is invalid");
        require(std::isfinite(time_s), "PD pulse time overflows");
        if (row)
          require(time_s > timeline.history_times[row - 1],
                  "PD pulse times must increase strictly");
        set_history_row(timeline, row, id, time_s);
      }

      const double end_s = nominal[timeline.history_count];
      require(std::isfinite(end_s) && end_s > sampling.window_times_s[sampling.window_count - 1],
              "PD final receive-window boundary must follow its pulse");
      finish_history(timeline, end_s);
      nominal.pop_back();
      timeline.pd_nominal_s = std::move(nominal);
    }

    // Explicit pulse times and their transmission ID list plus `offset`; no
    // generated history.
    void explicit_times(Sampling& sampling, const Params& params, std::int64_t offset) {
      const ParamList times =
          list(get(params, "pulse_times_s"), 1, std::numeric_limits<std::int32_t>::max());
      const Params* ids = find(params, "transmission_ids");
      require(ids != nullptr, "explicit pulse_times_s require the transmission_ids list");
      sampling.transmission_ids = listed_ids(*ids, times.size);
      offset_ids(sampling.transmission_ids, offset);
      sampling.window_count = static_cast<std::int32_t>(times.size);
      sampling.window_times_s.resize(times.size);
      for (std::size_t i = 0; i < times.size; ++i) {
        sampling.window_times_s[i] = number(times.data[i]);
        if (i)
          require(sampling.window_times_s[i] > sampling.window_times_s[i - 1],
                  "point pulse times must increase strictly");
      }
    }

    // Normalize an authored receive Jones reference [[H re, H im], [V re, V im]].
    std::array<c64, 2> read_nominal_jones(const Params& reference) {
      const ParamList components = list(reference, 2, 2);
      double values[4]{}, largest = 0;
      for (std::size_t component = 0; component < 2; ++component) {
        const ParamList parts = list(components.data[component], 2, 2);
        for (std::size_t part = 0; part < 2; ++part) {
          double& value = values[2 * component + part];
          value = number(parts.data[part]);
          largest = std::max(largest, std::abs(value));
        }
      }
      require(largest > 0, "nominal receive Jones reference is zero");

      // Scale by the largest component first so the norm cannot overflow.
      double norm_squared = 0;
      for (double& value : values) {
        value /= largest;
        norm_squared += value * value;
      }
      const double length = std::sqrt(norm_squared);
      std::array<c64, 2> jones{};
      for (std::size_t component = 0; component < 2; ++component)
        jones[component] = {static_cast<float>(values[2 * component] / length),
                            static_cast<float>(values[2 * component + 1] / length)};
      return jones;
    }

    // Stepped-FD SAR rows: scene reference point and the SAR scalar rows,
    // each given once for all pulses or once per pulse.
    void read_sar_rows(Sampling& sampling, const Params& params) {
      const auto count = static_cast<std::size_t>(sampling.window_count);
      const ParamList srp_rows = list(get(params, "srp_scene_m"), 1, count);
      require(srp_rows.size == 1 || srp_rows.size == count,
              "SRP rows must cover one or every pulse");
      sampling.srp_scene_m.resize(count);
      for (std::size_t i = 0; i < count; ++i)
        sampling.srp_scene_m[i] = vector3(srp_rows.data[srp_rows.size == 1 ? 0 : i]);

      const ParamList afdop = list(get(params, "sar_afdop"), 1, count);
      const ParamList toa1 = list(get(params, "sar_toa1_s"), 1, count);
      const ParamList toa2 = list(get(params, "sar_toa2_s"), 1, count);
      require((afdop.size == 1 || afdop.size == count) && (toa1.size == 1 || toa1.size == count) &&
                  (toa2.size == 1 || toa2.size == count),
              "FD scalar rows must cover one or every pulse");
      sampling.sar_afdop.resize(count);
      sampling.sar_toa1_s.resize(count);
      sampling.sar_toa2_s.resize(count);
      for (std::size_t i = 0; i < count; ++i) {
        sampling.sar_afdop[i] = number(afdop.data[afdop.size == 1 ? 0 : i]);
        sampling.sar_toa1_s[i] = number(toa1.data[toa1.size == 1 ? 0 : i]);
        sampling.sar_toa2_s[i] = number(toa2.data[toa2.size == 1 ? 0 : i]);
        require(sampling.sar_toa1_s[i] <= sampling.sar_toa2_s[i],
                "FD SAR scalar interval is invalid");
      }
      require(sampling.axis0 > 0, "invalid FD sample profile");
    }
  }  // namespace

  Timeline::Timeline(const Params& params, const Timeline* identity) {
    if (const Params* reference = find(params, "nominal_rx_jones")) {
      nominal_rx_jones = read_nominal_jones(*reference);
      nominal_rx_jones_authored = true;
    }

    const ParamString domain = text(get(params, "domain"));
    sampling.domain = equal(domain, "fast_time") ? Domain::fast_time : Domain::fd_stepped;
    sampling.collection_id =
        identity ? identity->sampling.collection_id
                 : static_cast<std::uint64_t>(integer(get(params, "collection_id")));
    // The authored IDs are offset as they are read.
    id_offset = identity ? identity->id_offset : integer(params, "transmission_id_offset", 0);
    require(id_offset >= 0, "timeline transmission_id_offset must be nonnegative");
    require(id_offset == 0 || equal(text(get(params, "domain")), "fast_time"),
            "timeline transmission_id_offset needs a fast-time timeline");
    sampling.first_window = integer(get(params, "first_window"));
    sampling.epoch =
        identity ? identity->sampling.epoch : Epoch{integer(get(params, "epoch_gps_ns"))};

    const Params* timing = find(params, "timing");
    if (equal(domain, "dechirped")) {
      sampling.domain = Domain::dechirped;
      read_fmcw(*this, get(params, "fmcw"));
    } else if (timing && sampling.domain == Domain::fd_stepped) {
      generated_fd_times(*this, *timing, params);
    } else if (timing) {
      generated_pd_times(*this, *timing, params);
    } else {
      explicit_times(sampling, params, id_offset);
    }

    const std::int64_t sample_count = integer(get(params, "sample_count"));
    require(sample_count >= 1 && sample_count <= std::numeric_limits<std::int32_t>::max(),
            "sample_count must be a positive signed 32-bit count");
    sampling.sample_count = static_cast<std::int32_t>(sample_count);
    sampling.carrier_hz = number(get(params, "carrier_hz"));
    sampling.peak_power_w = number(get(params, "peak_power_w"));
    sampling.tx_loss = real(params, "tx_loss", 1);
    sampling.axis0 = number(get(params, "axis0"));
    sampling.axis_step = number(get(params, "axis_step"));
    sampling.receiver_id = static_cast<std::uint32_t>(integer(get(params, "receiver_id")));
    sampling.transmitter_id = static_cast<std::uint32_t>(integer(get(params, "transmitter_id")));
    sampling.tx_phase_ref_id = static_cast<std::uint32_t>(integer(get(params, "tx_phase_ref_id")));
    sampling.rx_phase_ref_id = static_cast<std::uint32_t>(integer(get(params, "rx_phase_ref_id")));
    require(integer(params, "waveform_id", 0) == 0, "point timeline supports waveform zero only");
    require(sampling.carrier_hz > 0 && sampling.carrier_hz <= 1e12 &&
                sampling.peak_power_w <= std::numeric_limits<float>::max() &&
                sampling.tx_loss >= 1 && std::isfinite(sampling.tx_loss) && sampling.axis_step > 0,
            "invalid point sampling/power");
    require(std::isfinite(sampling.axis0 +
                          static_cast<double>(sampling.sample_count - 1) * sampling.axis_step),
            "point sample axis overflows");
    require(
        sampling.first_window <= std::numeric_limits<std::int64_t>::max() - sampling.window_count,
        "point collection window overflow");

    if (const Params* link = find(params, "geometry"); link && equal(text(*link), "bistatic")) {
      require(sampling.domain == Domain::fast_time,
              "geometry bistatic needs a fast_time timeline; bistatic FMCW and FD are not "
              "supported yet");
      geometry = LinkGeometry::bistatic;
    }
    if (sampling.domain == Domain::fd_stepped) read_sar_rows(sampling, params);
    // A dechirped timeline is completed by its waveform binding.
    if (sampling.domain != Domain::dechirped) finish();
  }

  ModelInfo Timeline::info() const noexcept {
    return model_info("curf.simulation.timeline", "ITimeline");
  }

  // A dechirped timeline reads its ramp laws and support from the bound FMCW
  // waveform: one law for a sawtooth, two (up, down) for triangle pairs.
  Status Timeline::bind(const ModelBindings& bindings) noexcept {
    if (bound_ || prepared_)
      return invalid("timeline model binding must happen once, before prepare");
    const IModel* model = bindings.at(0);
    if (sampling.domain != Domain::dechirped) {
      if (model) return invalid("only a dechirped timeline binds a waveform");
      bound_ = true;
      return success();
    }
    const auto* waveform = dynamic_cast<const IWaveform*>(model);
    if (!waveform) return invalid("a dechirped timeline needs its FMCW waveform binding");
    const std::int32_t law_count = waveform->count();
    if (law_count < 1 || law_count > 2)
      return unsupported(
          "a dechirped timeline needs one ramp law (sawtooth) or two (triangle up and down)");

    std::array<WaveformForm, 2> forms{};
    for (std::int32_t id = 0; id < law_count; ++id) {
      const Status status = waveform->form(static_cast<std::uint32_t>(id), forms[id]);
      if (!is_ok(status)) return status;
      const WaveformForm& form = forms[id];
      if (form.family != WaveformFamily::fmcw)
        return unsupported("a dechirped timeline needs an FMCW waveform form (WaveformForm::fmcw)");
      if (form.sample_origin_s != 0 || !std::isfinite(form.support_end_s) ||
          !(form.support_end_s > 0) || form.support_end_s != forms[0].support_end_s ||
          form.fmcw.author_sample_rate_hz != forms[0].fmcw.author_sample_rate_hz)
        return invalid("FMCW ramp laws need one common support [0, L) and authoring grid");
      fmcw.laws[id] = form.fmcw;
    }
    fmcw.law_count = law_count;
    fmcw.spec.ramp_duration_s = forms[0].support_end_s;
    fmcw.spec.pairs = law_count == 2;
    fmcw.spec.author_sample_rate_hz = forms[0].fmcw.author_sample_rate_hz;
    try {
      // Every ADC sample lies within the ramp support [0, L): a later sample would dechirp
      // against the ramp law extrapolated past the ramp's end.
      require(sampling.axis0 + static_cast<double>(sampling.sample_count - 1) * sampling.axis_step <
                  fmcw.spec.ramp_duration_s,
              "dechirped ADC samples must end within the ramp: axis0 + (sample_count - 1) "
              "axis_step must be below the ramp duration");
      generated_fmcw_times();
      finish();
    } catch (const ParamError& error) {
      return invalid(error.message);
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "FMCW timeline allocation failed");
    }
    bound_ = true;
    return success();
  }

  // Every declared ramp from first_window on is one receive window starting
  // at its ramp start, and the ramp ID is the transmission ID. Up to
  // history_ramps earlier declared ramps are fill transmissions.
  void Timeline::generated_fmcw_times() {
    require(is_ok(radio::prepare_fmcw_schedule(fmcw.spec, fmcw.schedule)),
            "invalid FMCW ramp timing");
    if (fmcw.ddm_transmitters) {
      const Status status = validate_ddm_code(
          {fmcw.ddm_offsets, fmcw.ddm_initial_phase_rad, fmcw.ddm_phase_codes_rad},
          fmcw.ddm_transmitters,
          static_cast<std::int32_t>(fmcw.spec.ramp_count),
          fmcw.spec.pairs);
      require(is_ok(status), status.message);
    }
    const radio::FmcwSchedule& schedule = fmcw.schedule;
    const std::int64_t first_ramp = fmcw.spec.first_ramp_id;
    const std::int64_t end_ramp = first_ramp + fmcw.spec.ramp_count;
    const std::int64_t fills = std::min(fmcw.history_ramps, sampling.first_window - first_ramp);
    require(end_ramp - sampling.first_window + fills <= INT32_MAX,
            "FMCW ramp count exceeds the source-row representation");
    fill_count = static_cast<std::int32_t>(fills);
    resize_history(*this, static_cast<std::int32_t>(sampling.window_count + fills));

    for (std::int32_t row = 0; row < history_count; ++row) {
      const std::int64_t id = sampling.first_window - fills + row;
      double start_s = 0;
      require(is_ok(radio::fmcw_ramp_start(schedule, id, start_s)), "invalid FMCW ramp");
      set_history_row(*this, row, id, start_s);
    }

    // The last window ends one ramp-to-ramp gap after it starts.
    const double last_start_s = history_times[history_count - 1];
    finish_history(
        *this,
        last_start_s + (fmcw.spec.pairs ? fmcw.spec.ramp_duration_s : schedule.period_s));

    // Look back far enough to cover the largest span of history ramps any
    // window uses, plus half the shortest ramp-to-ramp gap.
    const std::int64_t history_ramps = fmcw.history_ramps;
    double longest_gap_s = 0, shortest_step_s = std::numeric_limits<double>::infinity();
    for (std::int64_t id = sampling.first_window; id < end_ramp && history_ramps > 0; ++id) {
      double gap_s = 0;
      require(
          is_ok(
              radio::fmcw_ramp_gap(schedule, std::max(first_ramp, id - history_ramps), id, gap_s)),
          "invalid FMCW ramp gap");
      longest_gap_s = std::max(longest_gap_s, gap_s);
      if (id > first_ramp) {
        require(is_ok(radio::fmcw_ramp_gap(schedule, id - 1, id, gap_s)), "invalid FMCW ramp gap");
        shortest_step_s = std::min(shortest_step_s, gap_s);
      }
    }
    if (!std::isfinite(shortest_step_s)) shortest_step_s = schedule.period_s;
    lookback_s = history_ramps > 0 ? longest_gap_s + 0.5 * shortest_step_s : 0;
  }

  namespace {
    // Set uniform_pri and pri_s from the window times: nominal intervals within
    // 64 ulp of the first are uniform.
    void uniform_interval(const double* times,
                          std::int32_t windows,
                          TimelineDescription& value) noexcept {
      const double pri_s = windows >= 2 ? times[1] - times[0] : 0;
      bool uniform = windows >= 2 && std::isfinite(pri_s) && pri_s > 0;
      for (std::int32_t i = 1; uniform && i < windows; ++i) {
        const double interval_s = times[i] - times[i - 1];
        const double scale = std::max({std::abs(times[i]), std::abs(times[i - 1]), pri_s});
        uniform =
            std::isfinite(interval_s) &&
            std::abs(interval_s - pri_s) <= 64 * std::numeric_limits<double>::epsilon() * scale;
      }
      value.uniform_pri = uniform;
      value.pri_s = uniform ? pri_s : 0;
    }
  }  // namespace

  namespace {
    // Whether two generated histories give every window the same transmit_history rows:
    // window i hears rows with times in [start_i - lookback, start_{i+1}) (the last window
    // ends at end_s), and its look-back must start at or after the first row either way.
    // Window starts are the rows after the fills. Pointers only advance: times increase.
    bool same_history(const double* a,
                      const double* b,
                      std::int32_t rows,
                      std::int32_t fills,
                      std::int32_t windows,
                      double end_s,
                      double lookback_s) noexcept {
      std::int32_t lower_a = 0, lower_b = 0, upper_a = 0, upper_b = 0;
      for (std::int32_t i = 0; i < windows; ++i) {
        const double begin_a = a[fills + i] - lookback_s, begin_b = b[fills + i] - lookback_s;
        const double stop_a = i + 1 < windows ? a[fills + i + 1] : end_s;
        const double stop_b = i + 1 < windows ? b[fills + i + 1] : end_s;
        if ((begin_a < a[0]) != (begin_b < b[0])) return false;
        while (lower_a < rows && a[lower_a] < begin_a) ++lower_a;
        while (lower_b < rows && b[lower_b] < begin_b) ++lower_b;
        upper_a = std::max(upper_a, lower_a);
        upper_b = std::max(upper_b, lower_b);
        while (upper_a < rows && a[upper_a] < stop_a) ++upper_a;
        while (upper_b < rows && b[upper_b] < stop_b) ++upper_b;
        if (lower_a != lower_b || upper_a != upper_b) return false;
      }
      return true;
    }
  }  // namespace

  // With receive history every ADC window must end within its own PRI, so a
  // window never hears its successor's transmission. Then derive the
  // description: nominal intervals within 64 ulp of the first are uniform.
  void Timeline::finish() {
    const std::int32_t windows = sampling.window_count;
    if (receive_history())
      for (std::int32_t i = 0; i < windows; ++i) {
        const double end = sampling.window_times_s[i] + sampling.axis0 +
                           sampling.sample_count * sampling.axis_step;
        require(sampling.axis0 >= 0 && std::isfinite(end) && end <= window_edges[i + 1],
                "PD history receive samples must fit within each PRI");
      }

    TimelineDescription& value = description_;
    value = {};
    value.domain = sampling.domain;
    value.sample_count = sampling.sample_count;
    value.axis0 = sampling.axis0;
    value.axis_step = sampling.axis_step;
    value.collection_id = sampling.collection_id;
    value.collection_epoch = sampling.epoch;
    value.first_window = sampling.first_window;
    value.planned_windows = windows;
    value.carrier_hz = sampling.carrier_hz;
    value.lookback_s = receive_history() ? lookback_s : 0;
    value.tx_loss = sampling.tx_loss;
    value.ddm_transmitters = fmcw.ddm_transmitters;
    if (value.ddm_transmitters)
      value.ddm_history_ramps = static_cast<std::int32_t>(fmcw.history_ramps);
    value.receiver_id = sampling.receiver_id;
    value.transmitter_id = sampling.transmitter_id;
    value.tx_phase_ref_id = sampling.tx_phase_ref_id;
    value.rx_phase_ref_id = sampling.rx_phase_ref_id;
    value.nominal_rx_jones = nominal_rx_jones;
    value.nominal_rx_jones_authored = nominal_rx_jones_authored;
    value.geometry = geometry;
    value.bounded = true;
    value.constant_carrier = true;

    uniform_interval(sampling.window_times_s.data(), windows, value);
    // The authored IDs (without transmission_id_offset) are the base of every
    // later collection's IDs, and their largest is the per-dwell step.
    configured_ids_ = generated_timing ? history_ids : sampling.transmission_ids;
    for (std::int64_t& id : configured_ids_) id -= id_offset;
    id_step_ = *std::max_element(configured_ids_.begin(), configured_ids_.end());
    original_ids_ = configured_ids_;
    configured_ids_kept_ = true;
    complete_ = true;
  }

  // Truth output must be decided before prepare warms the kernels.
  Status Timeline::set_truth_enabled(bool enabled) noexcept {
    if (prepared_ && enabled != truth_enabled_)
      return invalid("timeline truth setting cannot change after prepare");
    truth_enabled_ = enabled;
    return success();
  }

  // Check the phase references exist, then warm every simulation kernel on
  // the setup stream so the first block does not pay for module loading.
  Status Timeline::prepare(const RunContext& run) noexcept {
    if (!complete_)
      return invalid("a dechirped timeline needs its waveform binding before prepare");
    Status status = prepare_once(prepared_, run);
    if (!is_ok(status)) return status;

    bool has_tx_reference = false, has_rx_reference = false;
    for (int i = 0; i < run.phases->phase_count; ++i) {
      has_tx_reference |= run.phases->phases[i].id == sampling.tx_phase_ref_id;
      has_rx_reference |= run.phases->phases[i].id == sampling.rx_phase_ref_id;
    }
    if (!has_tx_reference || !has_rx_reference) {
      prepared_ = false;
      return invalid("timeline references an absent phase ID");
    }

    Stream stream;
    status = prepare_stream(run, stream);
    if (!is_ok(status)) {
      prepared_ = false;
      return status;
    }
    status = warm_schedule_kernel(stream.handle());
    if (is_ok(status)) status = warm_waveform_kernels(stream.handle());
    if (is_ok(status)) status = warm_antenna_kernels(stream.handle());
    if (is_ok(status)) status = warm_carrier_link_kernels(stream.handle());
    if (is_ok(status)) status = warm_scattering_kernels(stream.handle(), truth_enabled_);
    if (is_ok(status)) status = warm_synthesis_kernels(stream.handle());
    if (is_ok(status)) status = warm_sar_kernel(stream.handle());

    // Wait even after a launch error, but report the first error.
    const Status completion = stream.synchronize();
    if (is_ok(status)) status = completion;
    if (!is_ok(status)) prepared_ = false;
    return status;
  }

  double Timeline::collection_end_s() const noexcept {
    const std::int32_t windows = sampling.window_count;
    if (generated_timing) return window_edges[windows];
    const double last_s = sampling.window_times_s[windows - 1];
    return description_.uniform_pri
               ? last_s + description_.pri_s
               : last_s + sampling.axis0 + sampling.sample_count * sampling.axis_step;
  }

  Status Timeline::restart_ready() const noexcept {
    if (!complete_ || !prepared_) return invalid("timeline re-arm needs a prepared timeline");
    // Stepped FD stays refused: among other things, synthesis fills its
    // physical-FD weights from the waveform spectrum once (prepare_fd_weights),
    // so lifting this needs that fill redone after a code change (B2).
    if (sampling.domain != Domain::fast_time)
      return unsupported("timeline re-arm supports fast-time timelines only");
    return success();
  }

  // Stage the next collection: check the start and the ID range, then stage
  // the next collection ID and dwell.
  Status Timeline::next_collection(const Epoch* start, CollectionStart& out) noexcept {
    staged_.valid = false;
    const Status ready = restart_ready();
    if (!is_ok(ready)) return ready;

    // The current collection ends at E_k plus its duration, to the nearest ns.
    const double end_s = collection_end_s();
    if (!std::isfinite(end_s) || std::abs(end_s) > 0x1p32)
      return invalid("timeline collection end is not representable");
    const std::int64_t end_ns = std::llround(end_s * 1e9);
    if ((end_ns > 0 && sampling.epoch.gps_ns > INT64_MAX - end_ns) ||
        (end_ns < 0 && sampling.epoch.gps_ns < INT64_MIN - end_ns))
      return invalid("timeline collection end exceeds the Epoch range");
    const Epoch end{sampling.epoch.gps_ns + end_ns};
    const Epoch epoch = start ? *start : end;
    if (epoch.gps_ns < end.gps_ns)
      return invalid("dwells may not overlap: the next collection starts before this one ends");

    // The next collection's IDs move by the current collection's largest base ID, and stay
    // representable with the base IDs it is laid out with (stage).
    if (sampling.collection_id == std::numeric_limits<std::uint64_t>::max() ||
        shift_ > INT64_MAX - id_step_)
      return failure(StatusCode::work_limit, "timeline collection or transmission IDs overflow");
    return stage(epoch, sampling.collection_id + 1, dwell_ + 1, shift_ + id_step_, out);
  }

  // Stage the configured collection again at `*start` (or its current epoch):
  // the same collection ID, dwell and transmission IDs, so the same jitter.
  Status Timeline::restage_collection(const Epoch* start, CollectionStart& out) noexcept {
    staged_.valid = false;
    const Status ready = restart_ready();
    if (!is_ok(ready)) return ready;
    if (dwell_ != 0) return invalid("timeline restage supports the configured collection only");
    return stage(start ? *start : sampling.epoch, sampling.collection_id, dwell_, shift_, out);
  }

  // Lay the collection out with the pending layout when replace_params left one, else the
  // current one; offset every base ID by transmission_id_offset plus `shift` (which the
  // collection start reports while the base IDs are the configured ones), redraw generated
  // PD jitter from those IDs, and refuse a restart that would change the window sampling or
  // the description beyond its epoch and collection ID (and the values replace_params
  // replaced).
  Status Timeline::stage(Epoch epoch,
                         std::uint64_t collection_id,
                         std::uint64_t dwell,
                         std::int64_t shift,
                         CollectionStart& out) noexcept {
    const bool replaced = replaced_;
    const std::vector<std::int64_t>& base = replaced ? pending_.base_ids : configured_ids_;
    const std::vector<double>& nominal = replaced ? pending_.nominal_s : pd_nominal_s;
    const std::uint64_t seed = replaced ? pending_.jitter_seed : pd_jitter_seed;
    const double bound_s = replaced ? pending_.jitter_bound_s : pd_jitter_bound_s;
    const std::int64_t step = replaced ? pending_.step : id_step_;
    const std::int32_t windows = replaced ? pending_.windows : sampling.window_count;
    if (shift < 0 || step > INT64_MAX - id_offset - shift)
      return failure(StatusCode::work_limit, "timeline collection or transmission IDs overflow");
    const std::int64_t offset = id_offset + shift;

    try {
      staged_.ids.resize(base.size());
      staged_.times.resize(base.size());
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "timeline re-arm allocation failed");
    }
    const RngKey key = pd_jitter_key(seed, collection_id);
    for (std::size_t row = 0; row < base.size(); ++row) {
      const std::int64_t id = base[row] + offset;
      staged_.ids[row] = id;
      if (!generated_timing) {
        staged_.times[row] = sampling.window_times_s[row];
        continue;
      }
      // Generated PD redraws its jitter as a fresh run of this collection would; a pending
      // layout always has its nominal times.
      double time_s = nominal.empty() ? history_times[row] : 0.0;
      if (!nominal.empty() && !pd_jittered_time(key, id, nominal[row], bound_s, time_s))
        return invalid("PD jitter identity is invalid");
      if (!std::isfinite(time_s) || (row && !(time_s > staged_.times[row - 1])))
        return invalid("PD pulse times must increase strictly");
      staged_.times[row] = time_s;
    }

    // Window times and edges: rows after the fills; the last edge is the layout's end.
    const double* window_times = staged_.times.data() + (generated_timing ? fill_count : 0);
    if (generated_timing) {
      const double end_s = replaced ? pending_.end_s : window_edges[windows];
      if (!(end_s > window_times[windows - 1]))
        return invalid("PD final receive-window boundary must follow its pulse");
      if (receive_history())
        for (std::int32_t i = 0; i < windows; ++i) {
          const double next_edge = i + 1 < windows ? window_times[i + 1] : window_edges[windows];
          const double gate_end =
              window_times[i] + sampling.axis0 + sampling.sample_count * sampling.axis_step;
          if (!(std::isfinite(gate_end) && gate_end <= next_edge))
            return invalid("PD history receive samples must fit within each PRI");
        }
      // The blocks' tx_count and the stages' capacities were fixed by the configured
      // collection, so every window must still hear the same history rows.
      if (receive_history() && pd_jitter_bound_s > 0 &&
          !same_history(history_times.data(),
                        staged_.times.data(),
                        history_count,
                        fill_count,
                        windows,
                        window_edges[windows],
                        lookback_s))
        return invalid(
            "re-arm would change the windows' transmit history (jitter against an exact "
            "look-back edge); prepare a new run, since every re-arm of this Session redraws "
            "the same jitter");
    }

    // A replaced layout gives the description a fresh timeline of it would have: its window
    // count, axis0 and pulse interval. Without one, the interval must stay.
    TimelineDescription description = description_;
    description.collection_id = collection_id;
    description.collection_epoch = epoch;
    if (replaced) {
      description.planned_windows = windows;
      description.axis0 = pending_.axis0;
    }
    uniform_interval(window_times, windows, description);
    if (!replaced && (description.uniform_pri != description_.uniform_pri ||
                      description.pri_s != description_.pri_s))
      return unsupported("re-arm would change the timeline's pulse interval; prepare a new run");

    const bool configured_ids = replaced ? pending_.configured_ids : configured_ids_kept_;
    staged_.epoch = epoch;
    staged_.collection_id = collection_id;
    staged_.dwell = dwell;
    staged_.shift = shift;
    staged_.replaced = replaced;
    staged_.configured_ids = configured_ids;
    staged_.description = description;
    staged_.valid = true;
    out = {description, dwell, configured_ids ? shift : kUnknownTransmissionIdShift};
    return success();
  }

  Status Timeline::check_collection_start(const CollectionStart& start) const noexcept {
    if (!staged_.valid || start.dwell != staged_.dwell ||
        start.timeline.collection_id != staged_.collection_id ||
        start.timeline.collection_epoch.gps_ns != staged_.epoch.gps_ns)
      return invalid("timeline collection start differs from its staged restart");
    return success();
  }

  // Commit the staged rows in place. A collection laid out with the pending layout first
  // makes it current: the tables take its size within the capacity replace_params reserved,
  // and the layouts are swapped, so nothing allocates.
  Status Timeline::apply_collection_start(const CollectionStart& start) noexcept {
    Status status = check_collection_start(start);
    if (!is_ok(status)) return status;
    if (staged_.replaced) {
      const std::int32_t windows = pending_.windows;
      const auto rows = static_cast<std::size_t>(windows);
      if (sampling.window_times_s.capacity() < rows ||
          sampling.transmission_ids.capacity() < rows || history_times.capacity() < rows ||
          history_ids.capacity() < rows || window_edges.capacity() < rows + 1)
        return failure(StatusCode::internal, "timeline tables lack the reserved capacity");
      sampling.window_count = windows;
      history_count = windows;
      sampling.window_times_s.resize(rows);
      sampling.transmission_ids.resize(rows);
      history_times.resize(rows);
      history_ids.resize(rows);
      window_edges.resize(rows + 1);
      window_edges[rows] = pending_.end_s;
      sampling.axis0 = pending_.axis0;
      pd_nominal_s.swap(pending_.nominal_s);
      configured_ids_.swap(pending_.base_ids);
      id_step_ = pending_.step;
      pd_jitter_seed = pending_.jitter_seed;
      pd_jitter_bound_s = pending_.jitter_bound_s;
      configured_ids_kept_ = pending_.configured_ids;
      replaced_ = false;
    }
    for (std::size_t row = 0; row < staged_.ids.size(); ++row) {
      if (generated_timing)
        set_history_row(*this,
                        static_cast<std::int32_t>(row),
                        staged_.ids[row],
                        staged_.times[row]);
      else
        sampling.transmission_ids[row] = staged_.ids[row];
    }
    sampling.epoch = staged_.epoch;
    sampling.collection_id = staged_.collection_id;
    description_ = staged_.description;
    dwell_ = staged_.dwell;
    shift_ = staged_.shift;
    staged_.valid = false;
    return success();
  }

  Status Timeline::ddm_code(DdmCodeDescription& out) const noexcept {
    if (!complete_ || !fmcw.ddm_transmitters) return unsupported("timeline has no DDM codes");
    out = {fmcw.ddm_transmitters,
           static_cast<std::int32_t>(fmcw.spec.ramp_count),
           fmcw.spec.pairs ? 2 : 1,
           fmcw.spec.first_ramp_id,
           fmcw.ddm_offsets,
           fmcw.ddm_initial_phase_rad,
           fmcw.ddm_phase_codes_rad};
    return success();
  }

  Status Timeline::describe(TimelineDescription& out) const noexcept {
    if (!complete_) return invalid("a dechirped timeline needs its waveform binding");
    out = description_;
    return success();
  }

  // The whole collection is one unit: return the windows from `from` to the
  // end, or nothing once past the end.
  Status Timeline::units(std::int64_t from,
                         std::int32_t maximum,
                         TimelineUnit* out,
                         std::int32_t* count) const noexcept {
    if (!prepared_ || from < 0 || maximum < 0 || !count || (maximum && !out))
      return invalid("invalid timeline unit query");
    *count = 0;
    if (from < sampling.first_window) return invalid("timeline query precedes first window");
    const std::int64_t offset = from - sampling.first_window;
    if (offset >= sampling.window_count || maximum == 0) return success();
    *out = {from, sampling.window_count - static_cast<std::int32_t>(offset)};
    *count = 1;
    return success();
  }

  // Fill the nominal receive rows for windows [first, first + count): nominal
  // transmission, receive time (seconds from `epoch`), sample axis and, for
  // stepped FD, the SAR rows. Poses are filled by the schedule stage.
  Status Timeline::windows(std::int64_t first,
                           std::int32_t count,
                           Epoch epoch,
                           Windows& out,
                           WindowSar& sar) const noexcept {
    if (!complete_ || count < 0 || first < sampling.first_window)
      return invalid("timeline window span differs");
    const std::int64_t offset = first - sampling.first_window;
    if (offset > sampling.window_count || count > sampling.window_count - offset)
      return invalid("timeline window span differs");

    for (const TensorView* view :
         {&out.NominalTx, &out.RcvTime, &out.SC0, &out.SCSS, &out.RxBeamId, &out.RxPhaseRefId}) {
      const DType dtype = view == &out.NominalTx                                 ? DType::i64
                          : (view == &out.RxBeamId || view == &out.RxPhaseRefId) ? DType::u32
                                                                                 : DType::f64;
      const Status status = host_view(*view, dtype, {count});
      if (!is_ok(status)) return status;
    }
    const bool stepped_fd = sampling.domain == Domain::fd_stepped;
    if (stepped_fd) {
      Status status = host_view(sar.SRPPos, DType::f64, {count, 3});
      if (!is_ok(status)) return status;
      for (const TensorView* view :
           {&sar.aFDOP, &sar.aFRR1, &sar.aFRR2, &sar.TOA1, &sar.TOA2, &sar.TDTropoSRP}) {
        status = host_view(*view, DType::f64, {count});
        if (!is_ok(status)) return status;
      }
    }

    for (int window = 0; window < count; ++window) {
      const auto row = static_cast<std::size_t>(offset + window);
      host_data<std::int64_t>(out.NominalTx)[window] =
          sampling.transmission_ids[row] * std::max(1, fmcw.ddm_transmitters);
      host_data<double>(out.RcvTime)[window] =
          seconds(sampling.epoch, epoch, sampling.window_times_s[row]);
      host_data<double>(out.SC0)[window] = sampling.axis0;
      host_data<double>(out.SCSS)[window] = sampling.axis_step;
      host_data<std::uint32_t>(out.RxBeamId)[window] = 0;
      host_data<std::uint32_t>(out.RxPhaseRefId)[window] = sampling.rx_phase_ref_id;
      if (stepped_fd) {
        std::copy(sampling.srp_scene_m[row].begin(),
                  sampling.srp_scene_m[row].end(),
                  host_data<double>(sar.SRPPos) + static_cast<std::ptrdiff_t>(window) * 3);
        host_data<double>(sar.aFDOP)[window] = sampling.sar_afdop[row];
        host_data<double>(sar.aFRR1)[window] = 0.0;
        host_data<double>(sar.aFRR2)[window] = 0.0;
        host_data<double>(sar.TOA1)[window] = sampling.sar_toa1_s[row];
        host_data<double>(sar.TOA2)[window] = sampling.sar_toa2_s[row];
        host_data<double>(sar.TDTropoSRP)[window] = 0.0;
      }
    }
    return success();
  }

  // Without receive history each window hears its own transmission. With it,
  // the history rows with times in [start of first window - lookback, end of
  // last window). Fails with work_limit rather than silently dropping an echo
  // when the history does not reach back far enough.
  Status Timeline::history_span(std::int64_t first,
                                std::int32_t count,
                                std::int32_t& row,
                                std::int32_t& rows) const noexcept {
    if (!complete_ || first < sampling.first_window || count < 0)
      return invalid("invalid timeline history span");
    const std::int64_t offset = first - sampling.first_window;
    if (offset > sampling.window_count || count > sampling.window_count - offset)
      return invalid("timeline history span exceeds the timeline");
    row = fill_count + static_cast<std::int32_t>(offset);
    rows = count;

    if (fmcw.ddm_transmitters) {
      // Mixed up/down gaps need a ramp count, not a duration threshold, to
      // associate the same emissions with each window across block partitions.
      const auto earlier =
          static_cast<std::int32_t>(std::min<std::int64_t>(row, fmcw.history_ramps));
      if (count) {
        row -= earlier;
        rows += earlier;
      }
      return success();
    }
    if (receive_history() && count) {
      double begin_s = window_edges[offset] - lookback_s;
      const double end_s = window_edges[offset + count];
      // FMCW declares a finite set of ramps; nothing transmits before the first.
      if (sampling.domain == Domain::dechirped) begin_s = std::max(begin_s, history_times[0]);
      if (!std::isfinite(begin_s) || begin_s < history_times[0])
        return failure(StatusCode::work_limit,
                       "fixed history has insufficient fill/look-back coverage");

      // History times increase strictly, so both bounds are binary searches;
      // a caller that asks window by window stays linear in the ramp count.
      const auto times_begin = history_times.begin();
      const auto times_end = times_begin + history_count;
      const auto lower = std::lower_bound(times_begin, times_end, begin_s);
      const auto upper = std::lower_bound(lower, times_end, end_s);
      row = static_cast<std::int32_t>(lower - times_begin);
      rows = static_cast<std::int32_t>(upper - lower);
    }
    return success();
  }

  Status Timeline::transmit_history(std::int64_t first,
                                    std::int32_t count,
                                    Epoch epoch,
                                    TransmitSlice& out) const noexcept {
    std::int32_t row = 0, rows = 0;
    const Status status = history_span(first, count, row, rows);
    return is_ok(status) ? transmission_rows(row, rows, epoch, out) : status;
  }

  Status Timeline::transmit_count(std::int64_t first,
                                  std::int32_t count,
                                  std::int32_t& out) const noexcept {
    std::int32_t row = 0;
    const Status status = history_span(first, count, row, out);
    if (!is_ok(status) || !fmcw.ddm_transmitters) return status;
    return ddm_emission_span(row, out, fmcw.ddm_transmitters, row, out);
  }

  std::uint32_t Timeline::waveform_id(std::int64_t id) const noexcept {
    if (sampling.domain != Domain::dechirped || fmcw.law_count < 2) return 0;
    return static_cast<std::uint32_t>((id - fmcw.spec.first_ramp_id) % fmcw.law_count);
  }

  std::uint32_t Timeline::tx_config_id(std::int64_t id) const noexcept {
    if (sampling.domain != Domain::dechirped) return 0;
    const auto period = static_cast<std::int64_t>(fmcw.tx_sequence.size());
    return fmcw.tx_sequence[static_cast<std::size_t>((id - fmcw.spec.first_ramp_id) % period)];
  }

  double Timeline::carrier(std::int64_t id) const noexcept {
    if (sampling.domain != Domain::dechirped) return sampling.carrier_hz;
    const double midpoint_s =
        sampling.axis0 + static_cast<double>(sampling.sample_count - 1) * sampling.axis_step / 2;
    return sampling.carrier_hz +
           radio::fmcw_modulation_frequency_hz(fmcw.laws[waveform_id(id)], midpoint_s);
  }

  // Transmissions in the GPS interval [begin, end).
  Status Timeline::transmissions(Epoch begin,
                                 Epoch end,
                                 Epoch epoch,
                                 TransmitSlice& out) const noexcept {
    if (end.gps_ns < begin.gps_ns) return invalid("invalid timeline transmission query");
    const double begin_s = seconds(begin, sampling.epoch, 0);
    const double end_s = seconds(end, sampling.epoch, 0);
    return transmission_span(begin_s, end_s, epoch, out);
  }

  Status Timeline::transmission_span(double begin_s,
                                     double end_s,
                                     Epoch epoch,
                                     TransmitSlice& out) const noexcept {
    if (!complete_ || !std::isfinite(begin_s) || !std::isfinite(end_s) || end_s < begin_s ||
        out.count < 0)
      return invalid("invalid timeline transmission query");
    const std::int32_t row_count = generated_timing ? history_count : sampling.window_count;
    const double* times = generated_timing ? history_times.data() : sampling.window_times_s.data();
    std::int32_t first = 0;
    while (first < row_count && times[first] < begin_s) ++first;
    std::int32_t end = first;
    while (end < row_count && times[end] < end_s) ++end;
    return transmission_rows(first, end - first, epoch, out);
  }

  // Copy transmission metadata into caller host storage: every non-pose field
  // must be a dense host rank-1 tensor of at least out.count rows. out.count
  // is the capacity on entry and the row count on success. Poses are separate.
  Status Timeline::transmission_rows(std::int32_t first,
                                     std::int32_t count,
                                     Epoch epoch,
                                     TransmitSlice& out) const noexcept {
    const std::int32_t row_count = generated_timing ? history_count : sampling.window_count;
    if (first < 0 || count < 0 || first > row_count || count > row_count - first || out.count < 0)
      return invalid("invalid timeline transmission rows");
    const int tx_per_ramp = std::max(1, fmcw.ddm_transmitters);
    if (fmcw.ddm_transmitters) {
      const Status status = ddm_emission_span(first, count, tx_per_ramp, first, count);
      if (!is_ok(status)) return status;
    }
    if (out.count < count)
      return failure(StatusCode::work_limit, "transmit slice exceeds the caller's capacity");
    if (out.code_phase_cycles.rank) {
      const Status status = host_view(out.code_phase_cycles, DType::f64, {out.count});
      if (!is_ok(status)) return status;
    }

    for (const TensorView* view : {&out.transmission_id,
                                   &out.TxTime,
                                   &out.carrier_hz,
                                   &out.peak_power_w,
                                   &out.transmitter_id,
                                   &out.kind,
                                   &out.tx_config_id,
                                   &out.waveform_id,
                                   &out.beam_cmd_id,
                                   &out.tx_pattern_id,
                                   &out.tx_phase_ref_id}) {
      const DType dtype = view == &out.transmission_id                     ? DType::i64
                          : view == &out.TxTime || view == &out.carrier_hz ? DType::f64
                          : view == &out.peak_power_w                      ? DType::f32
                          : view == &out.kind                              ? DType::u8
                                                                           : DType::u32;
      if ((view->device != Device::host && view->device != Device::host_pinned) ||
          view->dtype != dtype || view->rank != 1 || view->shape[0] < out.count ||
          (out.count && !view->data))
        return invalid("transmit slice needs host rank-1 fields of its capacity");
    }

    const double* times = generated_timing ? history_times.data() : sampling.window_times_s.data();
    const std::int64_t* ids =
        generated_timing ? history_ids.data() : sampling.transmission_ids.data();
    for (int j = 0; j < count; ++j) {
      const std::int32_t emission = first + j;
      const std::int32_t row = emission / tx_per_ramp;
      const int tx = emission % tx_per_ramp;
      host_data<std::int64_t>(out.transmission_id)[j] = ids[row] * tx_per_ramp + tx;
      if (out.code_phase_cycles.rank)
        host_data<double>(out.code_phase_cycles)[j] =
            fmcw.ddm_transmitters
                ? ddm_phase_cycles(
                      {fmcw.ddm_offsets, fmcw.ddm_initial_phase_rad, fmcw.ddm_phase_codes_rad},
                      static_cast<std::int32_t>(fmcw.spec.ramp_count),
                      fmcw.spec.pairs,
                      static_cast<std::int32_t>(ids[row] - fmcw.spec.first_ramp_id),
                      tx)
                : 0;
      host_data<double>(out.TxTime)[j] = seconds(sampling.epoch, epoch, times[row]);
      host_data<double>(out.carrier_hz)[j] = carrier(ids[row]);
      host_data<float>(out.peak_power_w)[j] = static_cast<float>(sampling.peak_power_w);
      host_data<std::uint32_t>(out.transmitter_id)[j] = sampling.transmitter_id;
      host_data<std::uint8_t>(out.kind)[j] = static_cast<std::uint8_t>(TxKind::radar_pulse);
      host_data<std::uint32_t>(out.tx_config_id)[j] =
          fmcw.ddm_transmitters ? static_cast<std::uint32_t>(tx) : tx_config_id(ids[row]);
      for (TensorView* view : {&out.beam_cmd_id, &out.tx_pattern_id})
        host_data<std::uint32_t>(*view)[j] = 0;
      host_data<std::uint32_t>(out.waveform_id)[j] = waveform_id(ids[row]);
      host_data<std::uint32_t>(out.tx_phase_ref_id)[j] = sampling.tx_phase_ref_id;
    }
    out.count = count;
    return success();
  }
}  // namespace curf::scene::detail
