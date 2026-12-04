// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The timeline's replaceable parameters (IParamUpdate): carrier_hz, peak_power_w and
 * tx_loss of a prepared fast-time timeline, and the receive layout of generated pulse timing
 * without fill pulses or look-back (pulse count, PRF or PRI pattern, jitter, transmission IDs
 * and axis0).
 *
 * A candidate timeline is constructed from the new parameters, as the factory would construct
 * it, and compared with this one apart from those values and the collection identity
 * (epoch_gps_ns, collection_id, transmission_id_offset), which the check ignores (the candidate
 * is constructed with this timeline's) and the replacement keeps. The transmit values apply at
 * once; a changed layout is held pending for the next collection start (timeline.cpp).
 */
#include <algorithm>
#include <bit>
#include <cstdint>
#include <new>
#include <vector>

#include "common/models.hpp"

namespace curf::scene::detail {
  namespace {
    // Bit equality: a value that keeps its exact representation (0.0 and -0.0 differ).
    bool same_bits(double a, double b) noexcept {
      return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
    }
    bool same_bits(const std::vector<double>& a, const std::vector<double>& b) noexcept {
      return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](double x, double y) {
        return same_bits(x, y);
      });
    }
  }  // namespace

  // Everything the configured parameters fix apart from the transmit values, the identity and,
  // when both timelines have a replaceable layout, that layout. Generated window times and
  // history IDs follow the identity (jitter is keyed by the collection and transmission IDs),
  // so the nominal times, the jitter law and the base IDs are compared instead; the uniform-PRI
  // flag follows from them and the identity, and the stage of each collection checks it. A
  // zero jitter bound draws no jitter, so the seed is compared only under a nonzero bound.
  bool Timeline::same_but_replaceable(const Timeline& other) const noexcept {
    const Sampling &a = sampling, &b = other.sampling;
    const auto same_jones = [](const std::array<c64, 2>& x, const std::array<c64, 2>& y) {
      return x[0] == y[0] && x[1] == y[1];
    };
    const bool fixed = a.domain == b.domain && a.sample_count == b.sample_count &&
                       a.first_window == b.first_window && same_bits(a.axis_step, b.axis_step) &&
                       a.receiver_id == b.receiver_id && a.transmitter_id == b.transmitter_id &&
                       a.tx_phase_ref_id == b.tx_phase_ref_id &&
                       a.rx_phase_ref_id == b.rx_phase_ref_id &&
                       same_jones(nominal_rx_jones, other.nominal_rx_jones) &&
                       nominal_rx_jones_authored == other.nominal_rx_jones_authored &&
                       geometry == other.geometry && generated_timing == other.generated_timing &&
                       fill_count == other.fill_count && same_bits(lookback_s, other.lookback_s);
    if (!fixed) return false;
    if (replaceable_layout() && other.replaceable_layout()) return true;
    // Generated timing on both sides before its window edges are read.
    const bool same_rows = generated_timing
                               ? same_bits(pd_nominal_s, other.pd_nominal_s) &&
                                     window_edges.size() == other.window_edges.size() &&
                                     (window_edges.empty() ||
                                      same_bits(window_edges.back(), other.window_edges.back()))
                               : same_bits(a.window_times_s, b.window_times_s);
    return a.window_count == b.window_count && same_bits(a.axis0, b.axis0) &&
           history_count == other.history_count &&
           same_bits(pd_jitter_bound_s, other.pd_jitter_bound_s) &&
           (pd_jitter_bound_s == 0 || pd_jitter_seed == other.pd_jitter_seed) && same_rows &&
           configured_ids_ == other.configured_ids_ && id_step_ == other.id_step_;
  }

  // The candidate is constructed on the host, as the factory would construct it, and compared
  // with this timeline. A replaceable layout is compared with the current one (bit for bit,
  // the seed only under a nonzero bound); when it differs and `layout` is given, the
  // candidate's layout is moved there.
  Status Timeline::candidate_values(const Params& params,
                                    TransmitValues& out,
                                    Layout* layout,
                                    bool& changed) const noexcept {
    if (!complete_ || sampling.domain != Domain::fast_time)
      return unsupported("timeline parameters change in place on a fast-time timeline only");
    try {
      // The candidate takes this timeline's identity: the entry's is ignored, so a value
      // there (an offset that would overflow the IDs, say) refuses nothing.
      Timeline candidate(params, this);
      if (candidate.sampling.domain != Domain::fast_time || !same_but_replaceable(candidate))
        return unsupported(
            "timeline parameters other than carrier_hz, peak_power_w, tx_loss, axis0 and the "
            "pulse timing of generated timing without fill pulses or look-back change by a "
            "rebuild");
      changed = false;
      if (replaceable_layout()) {
        const std::int32_t windows = candidate.sampling.window_count;
        const double end_s = candidate.window_edges[static_cast<std::size_t>(windows)];
        const double bound_s = candidate.pd_jitter_bound_s;
        changed =
            windows != sampling.window_count ||
            !same_bits(candidate.sampling.axis0, sampling.axis0) ||
            !same_bits(end_s, window_edges[static_cast<std::size_t>(sampling.window_count)]) ||
            !same_bits(candidate.pd_nominal_s, pd_nominal_s) ||
            !same_bits(bound_s, pd_jitter_bound_s) ||
            (bound_s != 0 && candidate.pd_jitter_seed != pd_jitter_seed) ||
            candidate.configured_ids_ != configured_ids_;
        if (changed && layout != nullptr) {
          layout->windows = windows;
          layout->axis0 = candidate.sampling.axis0;
          layout->end_s = end_s;
          layout->nominal_s = std::move(candidate.pd_nominal_s);
          layout->jitter_seed = candidate.pd_jitter_seed;
          layout->jitter_bound_s = bound_s;
          layout->configured_ids = candidate.configured_ids_ == original_ids_;
          layout->base_ids = std::move(candidate.configured_ids_);
          layout->step = candidate.id_step_;
        }
      }
      out = {candidate.sampling.carrier_hz,
             candidate.sampling.peak_power_w,
             candidate.sampling.tx_loss};
      return success();
    } catch (const ParamError& error) {
      return invalid(error.message);
    } catch (const Status& status) {
      return status;
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "timeline parameter check allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "timeline parameter check failed");
    }
  }

  Status Timeline::check_params(const Params& params) const noexcept {
    TransmitValues values{};
    bool changed = false;
    return candidate_values(params, values, nullptr, changed);
  }

  // The transmit rows read the sampling values per query; the description carries the carrier
  // and the loss to the next collection start. A changed layout waits for that start, with
  // host table capacity reserved for it here (the start does not allocate); parameters with
  // the current layout drop a pending one, which restores the timeline exactly. An uncommitted
  // restart is dropped: it was staged with the previous values.
  Status Timeline::replace_params(const Params& params) noexcept {
    TransmitValues values{};
    Layout next;
    bool changed = false;
    const Status status = candidate_values(params, values, &next, changed);
    if (!is_ok(status)) return status;
    if (changed) {
      try {
        const auto rows = static_cast<std::size_t>(next.windows);
        sampling.window_times_s.reserve(rows);
        sampling.transmission_ids.reserve(rows);
        history_times.reserve(rows);
        history_ids.reserve(rows);
        window_edges.reserve(rows + 1);
      } catch (const std::bad_alloc&) {
        return failure(StatusCode::out_of_memory, "timeline parameter allocation failed");
      }
      pending_ = std::move(next);
    }
    replaced_ = changed;
    sampling.carrier_hz = values.carrier_hz;
    sampling.peak_power_w = values.peak_power_w;
    sampling.tx_loss = values.tx_loss;
    description_.carrier_hz = values.carrier_hz;
    description_.tx_loss = values.tx_loss;
    staged_.valid = false;
    ++revision_;
    return success();
  }

}  // namespace curf::scene::detail
