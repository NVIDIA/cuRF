// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief example.timeline.staggered: a fast-time radar schedule with a repeating PRI pattern.
 *
 * Pulse k is sent at t_k, with t_0 = start_time_s and t_(k+1) = t_k +
 * pri_s[k mod n] (seconds from epoch_gps_ns). Each pulse has one receive
 * window that starts at its transmission and samples sample_count points at
 * axis0 + i * axis_step after it. Window k's nominal transmission has ID
 * first_transmission_id + k. Every pulse uses one carrier, power and
 * waveform ID zero, and no earlier pulse echoes into a later window
 * (lookback_s = 0). describe() reports uniform_pri only when every pattern
 * entry is equal, so processing that needs a uniform PRI rejects a staggered
 * pattern when the pipeline is composed. Host-only model: no GPU work.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/core/status.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <iterator>
#include <limits>
#include <vector>

#include "radar_effects.hpp"

namespace example::radar_effects {
  namespace {
    using namespace curf;

    // At most this many PRI pattern entries and pulses.
    constexpr std::size_t maximum_pattern = 64;
    constexpr std::int64_t maximum_pulses = 1 << 20;

    constexpr ParamSchema id_schema{.type = ParamType::integer,
                                    .description = param_string("Nonnegative identifier."),
                                    .has_minimum = true,
                                    .minimum = {ParamKind::integer, {.integer = 0}}};
    constexpr ParamSchema count_schema{.type = ParamType::integer,
                                       .description = param_string("Positive count."),
                                       .has_minimum = true,
                                       .minimum = {ParamKind::integer, {.integer = 1}}};
    constexpr ParamSchema epoch_schema{.type = ParamType::integer,
                                       .description = param_string("GPS nanoseconds.")};
    constexpr ParamSchema real_schema{.type = ParamType::real};
    constexpr ParamSchema pri_schema{.type = ParamType::list,
                                     .description = param_string("Repeating PRI pattern, seconds."),
                                     .element = &real_schema,
                                     .min_items = 1,
                                     .has_max_items = true,
                                     .max_items = maximum_pattern};
    constexpr ParamField fields[] = {
        {.name = param_string("collection_id"), .schema = &count_schema, .required = true},
        {.name = param_string("first_window"),
         .schema = &id_schema,
         .has_default = true,
         .default_value = {ParamKind::integer, {.integer = 0}}},
        {.name = param_string("epoch_gps_ns"), .schema = &epoch_schema, .required = true},
        {.name = param_string("pulse_count"), .schema = &count_schema, .required = true},
        {.name = param_string("start_time_s"),
         .schema = &real_schema,
         .has_default = true,
         .default_value = {ParamKind::real, {.real = 0}}},
        {.name = param_string("pri_s"), .schema = &pri_schema, .required = true},
        {.name = param_string("first_transmission_id"),
         .schema = &count_schema,
         .has_default = true,
         .default_value = {ParamKind::integer, {.integer = 1}}},
        {.name = param_string("carrier_hz"), .schema = &real_schema, .required = true},
        {.name = param_string("peak_power_w"), .schema = &real_schema, .required = true},
        {.name = param_string("tx_loss"),
         .schema = &real_schema,
         .has_default = true,
         .default_value = {ParamKind::real, {.real = 1}}},
        {.name = param_string("sample_count"), .schema = &count_schema, .required = true},
        {.name = param_string("axis0"), .schema = &real_schema, .required = true},
        {.name = param_string("axis_step"), .schema = &real_schema, .required = true},
        {.name = param_string("receiver_id"), .schema = &id_schema, .required = true},
        {.name = param_string("transmitter_id"), .schema = &id_schema, .required = true},
        {.name = param_string("tx_phase_ref_id"), .schema = &id_schema, .required = true},
        {.name = param_string("rx_phase_ref_id"), .schema = &id_schema, .required = true}};
    constexpr ParamSchema schema{
        .type = ParamType::object,
        .description = param_string("Fast-time pulses on a staggered PRI."),
        .fields = fields,
        .field_count = std::size(fields)};

    constexpr ModelInfo metadata{"example.timeline.staggered",
                                 "ITimeline",
                                 1,
                                 0,
                                 0,
                                 ReusePolicy::immutable_model};

    Status invalid(const char* message) noexcept {
      return failure(StatusCode::invalid_argument, message);
    }

    // A dense host rank-1 view of the dtype with room for `rows` rows.
    bool host_rows(const TensorView& view, DType dtype, std::int64_t rows) noexcept {
      return (view.device == Device::host || view.device == Device::host_pinned) &&
             view.dtype == dtype && view.rank == 1 && view.shape[0] >= rows && (!rows || view.data);
    }

    template <class T>
    T* rows(const TensorView& view) noexcept {
      return static_cast<T*>(view.data);
    }

    class StaggeredTimeline final : public ITimeline {
     public:
      // Reads the schema-checked params; throws ParamError.
      explicit StaggeredTimeline(const Params& params) {
        const ParamList pattern = list(get(params, "pri_s"), 1, maximum_pattern);
        const std::int64_t pulses = integer(get(params, "pulse_count"));
        require(pulses >= 1 && pulses <= maximum_pulses,
                "staggered timeline needs 1 to 64 PRIs and a bounded pulse count");

        description_.domain = Domain::fast_time;
        description_.sample_count = static_cast<std::int32_t>(integer(get(params, "sample_count")));
        description_.axis0 = number(get(params, "axis0"));
        description_.axis_step = number(get(params, "axis_step"));
        description_.collection_id =
            static_cast<std::uint64_t>(integer(get(params, "collection_id")));
        description_.collection_epoch = {integer(get(params, "epoch_gps_ns"))};
        description_.first_window = integer(params, "first_window", 0);
        description_.planned_windows = pulses;
        description_.carrier_hz = number(get(params, "carrier_hz"));
        description_.tx_loss = real(params, "tx_loss", 1);
        description_.receiver_id = static_cast<std::uint32_t>(integer(get(params, "receiver_id")));
        description_.transmitter_id =
            static_cast<std::uint32_t>(integer(get(params, "transmitter_id")));
        description_.tx_phase_ref_id =
            static_cast<std::uint32_t>(integer(get(params, "tx_phase_ref_id")));
        description_.rx_phase_ref_id =
            static_cast<std::uint32_t>(integer(get(params, "rx_phase_ref_id")));
        description_.nominal_rx_jones = {c64{1, 0}, c64{0, 0}};
        description_.bounded = true;
        description_.constant_carrier = true;

        // Uniform only when every pattern entry is the same interval.
        bool uniform = true;
        std::vector<double> pri;
        for (std::size_t i = 0; i < pattern.size; ++i) {
          pri.push_back(number(pattern.data[i]));
          require(pri.back() > 0, "staggered PRIs must be positive and finite");
          uniform = uniform && pri.back() == pri.front();
        }
        description_.uniform_pri = uniform;
        description_.pri_s = uniform ? pri.front() : 0;

        times_s_.resize(static_cast<std::size_t>(pulses));
        times_s_[0] = real(params, "start_time_s", 0);
        for (std::int64_t k = 1; k < pulses; ++k)
          times_s_[k] = times_s_[k - 1] + pri[static_cast<std::size_t>(k - 1) % pri.size()];
        const double last_end_s =
            description_.axis0 +
            static_cast<double>(description_.sample_count - 1) * description_.axis_step;
        first_id_ = integer(params, "first_transmission_id", 1);
        require(
            description_.sample_count >= 1 && description_.axis_step > 0 &&
                std::isfinite(last_end_s) && description_.carrier_hz > 0 &&
                std::isfinite(times_s_.back()) && description_.tx_loss >= 1 &&
                description_.first_window <= std::numeric_limits<std::int64_t>::max() - pulses &&
                first_id_ >= 1,
            "staggered timeline sampling, carrier or times are invalid");
        power_ = number(get(params, "peak_power_w"));
      }

      ModelInfo info() const noexcept override { return metadata; }

      Status prepare(const RunContext&) noexcept override { return success(); }

      Status describe(TimelineDescription& out) const noexcept override {
        out = description_;
        return success();
      }

      std::int64_t total_windows() const noexcept override { return description_.planned_windows; }

      // The whole collection is one unit.
      Status units(std::int64_t from,
                   std::int32_t maximum,
                   TimelineUnit* out,
                   std::int32_t* count) const noexcept override {
        if (!count || maximum < 0 || (maximum && !out) || from < description_.first_window)
          return invalid("staggered timeline unit query differs");
        *count = 0;
        const std::int64_t offset = from - description_.first_window;
        if (offset >= description_.planned_windows || !maximum) return success();
        *out = {from, static_cast<std::int32_t>(description_.planned_windows - offset)};
        *count = 1;
        return success();
      }

      Status windows(std::int64_t first,
                     std::int32_t count,
                     Epoch epoch,
                     Windows& out,
                     WindowSar&) const noexcept override {
        std::int64_t offset = 0;
        Status status = span(first, count, offset);
        if (!is_ok(status)) return status;
        if (!host_rows(out.NominalTx, DType::i64, count) ||
            !host_rows(out.RcvTime, DType::f64, count) || !host_rows(out.SC0, DType::f64, count) ||
            !host_rows(out.SCSS, DType::f64, count) ||
            !host_rows(out.RxBeamId, DType::u32, count) ||
            !host_rows(out.RxPhaseRefId, DType::u32, count))
          return invalid("staggered timeline window rows need host storage");
        for (std::int32_t i = 0; i < count; ++i) {
          const std::int64_t pulse = offset + i;
          rows<std::int64_t>(out.NominalTx)[i] = first_id_ + pulse;
          rows<double>(out.RcvTime)[i] = rebased(epoch, times_s_[pulse]);
          rows<double>(out.SC0)[i] = description_.axis0;
          rows<double>(out.SCSS)[i] = description_.axis_step;
          rows<std::uint32_t>(out.RxBeamId)[i] = 0;
          rows<std::uint32_t>(out.RxPhaseRefId)[i] = description_.rx_phase_ref_id;
        }
        return success();
      }

      // Pulses whose absolute times lie in [t0, t1).
      Status transmissions(Epoch t0,
                           Epoch t1,
                           Epoch epoch,
                           TransmitSlice& out) const noexcept override {
        if (t1.gps_ns < t0.gps_ns) return invalid("staggered transmission interval differs");
        // Seconds of t0 and t1 after the timeline epoch.
        const double begin_s = -rebased(t0, 0), end_s = -rebased(t1, 0);
        const auto first = static_cast<std::int64_t>(
            std::lower_bound(times_s_.begin(), times_s_.end(), begin_s) - times_s_.begin());
        const auto last = static_cast<std::int64_t>(
            std::lower_bound(times_s_.begin(), times_s_.end(), end_s) - times_s_.begin());
        return transmission_rows(first, last - first, epoch, out);
      }

      // No look-back: windows hear only their own nominal pulses.
      Status transmit_history(std::int64_t first,
                              std::int32_t count,
                              Epoch epoch,
                              TransmitSlice& out) const noexcept override {
        std::int64_t offset = 0;
        const Status status = span(first, count, offset);
        return is_ok(status) ? transmission_rows(offset, count, epoch, out) : status;
      }

     private:
      // Windows [first, first + count) within the collection.
      Status span(std::int64_t first, std::int32_t count, std::int64_t& offset) const noexcept {
        offset = first - description_.first_window;
        if (count < 0 || first < description_.first_window ||
            offset > description_.planned_windows || count > description_.planned_windows - offset)
          return invalid("staggered timeline window span differs");
        return success();
      }

      // Seconds from `epoch` of a time t_s seconds after the timeline epoch;
      // the integer nanosecond difference is taken first.
      double rebased(Epoch epoch, double t_s) const noexcept {
        const long double difference_ns =
            static_cast<long double>(description_.collection_epoch.gps_ns - epoch.gps_ns);
        return static_cast<double>(difference_ns * 1e-9L + t_s);
      }

      // Copy pulses [first, first + count) into the caller's rows.
      Status transmission_rows(std::int64_t first,
                               std::int64_t count,
                               Epoch epoch,
                               TransmitSlice& out) const noexcept {
        if (count < 0 || out.count < 0) return invalid("staggered transmission rows differ");
        if (count > out.count)
          return failure(StatusCode::work_limit, "staggered transmissions exceed the capacity");
        if (!host_rows(out.transmission_id, DType::i64, count) ||
            !host_rows(out.TxTime, DType::f64, count) ||
            !host_rows(out.carrier_hz, DType::f64, count) ||
            !host_rows(out.peak_power_w, DType::f32, count) ||
            !host_rows(out.transmitter_id, DType::u32, count) ||
            !host_rows(out.kind, DType::u8, count) ||
            !host_rows(out.tx_config_id, DType::u32, count) ||
            !host_rows(out.waveform_id, DType::u32, count) ||
            !host_rows(out.beam_cmd_id, DType::u32, count) ||
            !host_rows(out.tx_pattern_id, DType::u32, count) ||
            !host_rows(out.tx_phase_ref_id, DType::u32, count))
          return invalid("staggered transmission rows need host storage");
        for (std::int64_t i = 0; i < count; ++i) {
          const std::int64_t pulse = first + i;
          rows<std::int64_t>(out.transmission_id)[i] = first_id_ + pulse;
          rows<double>(out.TxTime)[i] = rebased(epoch, times_s_[pulse]);
          rows<double>(out.carrier_hz)[i] = description_.carrier_hz;
          rows<float>(out.peak_power_w)[i] = static_cast<float>(power_);
          rows<std::uint32_t>(out.transmitter_id)[i] = description_.transmitter_id;
          rows<std::uint8_t>(out.kind)[i] = static_cast<std::uint8_t>(TxKind::radar_pulse);
          for (const TensorView* view :
               {&out.tx_config_id, &out.waveform_id, &out.beam_cmd_id, &out.tx_pattern_id})
            rows<std::uint32_t>(*view)[i] = 0;
          rows<std::uint32_t>(out.tx_phase_ref_id)[i] = description_.tx_phase_ref_id;
        }
        out.count = static_cast<std::int32_t>(count);
        return success();
      }

      TimelineDescription description_{};
      std::vector<double> times_s_;  // seconds from the timeline epoch, per pulse
      std::int64_t first_id_ = 1;
      double power_ = 0;
    };

    Status create(void*, const Params& params, IModel*& out) noexcept {
      return create_model<StaggeredTimeline>(out, params);
    }
  }  // namespace

  curf::Status register_staggered_timeline(curf::Registry& registry) noexcept {
    return registry.add_model({metadata, &schema, {nullptr, create, delete_model}, {}});
  }
}  // namespace example::radar_effects
