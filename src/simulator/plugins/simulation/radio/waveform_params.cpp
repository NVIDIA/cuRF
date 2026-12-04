// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The pulsed waveform's replaceable parameters (IParamUpdate) and its collection start.
 *
 * A candidate waveform is constructed from the new parameters, as the factory would construct
 * it (a named code generated from the same inputs is copied, not generated again), and
 * accepted when it has the configured family and its tables fit the prepared device tables: a
 * phase code of at most chip_capacity chips, a stepped-FM pulse of the configured step count.
 * Every other parameter of the family is replaceable: LFM duration and bandwidth, Gaussian
 * sigma and support, rectangular duration and support origin, a code's chips, chip count,
 * chip duration and support origin, a named code's code and sequence index, and the stepped-FM
 * sample rate, step duration and frequencies.
 *
 * replace_params installs the candidate's host state at once and leaves the device tables to
 * the next apply_collection_start, which uploads them; the state before the first replacement
 * since the last collection start is kept, so that a replacement with the parameters that
 * describe it (the Session's restore after a refusal) returns it exactly.
 */
#include <algorithm>
#include <bit>
#include <cstdint>
#include <new>
#include <optional>
#include <utility>
#include <vector>

#include "radio/radio_models.hpp"

namespace curf::scene::detail {
  namespace {
    bool same_bits(double a, double b) noexcept {
      return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
    }
    bool same_bits(const std::vector<double>& a, const std::vector<double>& b) noexcept {
      return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](double x, double y) {
        return same_bits(x, y);
      });
    }
    bool same_bits(const std::vector<c128>& a, const std::vector<c128>& b) noexcept {
      return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const c128& x, const c128& y) {
        return same_bits(x.real(), y.real()) && same_bits(x.imag(), y.imag());
      });
    }

    // The scalars of two laws of one family, bit for bit; the device pointers are not compared.
    bool same_law(const WaveformForm& a, const WaveformForm& b) noexcept {
      if (a.family != b.family || !same_bits(a.sample_origin_s, b.sample_origin_s) ||
          !same_bits(a.support_end_s, b.support_end_s) || !same_bits(a.energy_s, b.energy_s) ||
          !same_bits(a.bandwidth_hz, b.bandwidth_hz))
        return false;
      switch (a.family) {
        case WaveformFamily::lfm:
          return same_bits(a.lfm.duration_s, b.lfm.duration_s) &&
                 same_bits(a.lfm.bandwidth_hz, b.lfm.bandwidth_hz) &&
                 same_bits(a.lfm.slope_hz_per_s, b.lfm.slope_hz_per_s);
        case WaveformFamily::gaussian:
          return same_bits(a.gaussian.sigma_s, b.gaussian.sigma_s) &&
                 same_bits(a.gaussian.support_sigma, b.gaussian.support_sigma);
        case WaveformFamily::rectangular:
          return same_bits(a.rectangular.duration_s, b.rectangular.duration_s);
        case WaveformFamily::phase_code:
          return a.phase_code.count == b.phase_code.count &&
                 same_bits(a.phase_code.chip_duration_s, b.phase_code.chip_duration_s);
        case WaveformFamily::stepped_fm:
          return a.stepped_fm.step_count == b.stepped_fm.step_count &&
                 a.stepped_fm.samples_per_step == b.stepped_fm.samples_per_step &&
                 a.stepped_fm.total_samples == b.stepped_fm.total_samples &&
                 same_bits(a.stepped_fm.sample_rate_hz, b.stepped_fm.sample_rate_hz);
        default:
          return true;
      }
    }

    bool same_info(const WaveformInfo& a, const WaveformInfo& b) noexcept {
      return a.kind == b.kind && a.phase_policy == b.phase_policy &&
             same_bits(a.duration_s, b.duration_s) && same_bits(a.bandwidth_hz, b.bandwidth_hz) &&
             same_bits(a.chirp_slope_hz_per_s, b.chirp_slope_hz_per_s);
    }

    // Whether the model constructed from some parameters (`candidate`, never overridden) has
    // the state `kept` holds, apart from chips that replace_chips put over the parameters'.
    bool describes(const Waveform& candidate, const Waveform::HostState& kept) noexcept {
      return candidate.variant == kept.variant &&
             candidate.authored_capacity == kept.authored_capacity &&
             candidate.named == kept.named && same_info(candidate.description, kept.description) &&
             same_law(candidate.law, kept.law) &&
             same_bits(candidate.chip_storage, kept.overridden ? kept.param_chips : kept.chips) &&
             same_bits(candidate.edge_storage, kept.edges) &&
             same_bits(candidate.step_frequencies_hz, kept.step_frequencies_hz) &&
             same_bits(candidate.step_edges_s, kept.step_edges_s);
    }
  }  // namespace

  Status Waveform::candidate_of(const Params& params, std::optional<Waveform>& out) const noexcept {
    try {
      out.emplace(params, this);
    } catch (const ParamError& error) {
      return invalid(error.message);
    } catch (const Status& status) {
      return status;
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "waveform parameter check allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "waveform parameter check failed");
    }
    const Waveform& candidate = *out;
    if (candidate.variant != variant)
      return unsupported("a waveform family change needs a rebuild");
    if (law.family == WaveformFamily::phase_code) {
      if (candidate.authored_capacity != 0 && candidate.authored_capacity != chip_capacity)
        return unsupported("a waveform chip_capacity change needs a rebuild");
      if (candidate.law.phase_code.count > chip_capacity)
        return failure(StatusCode::work_limit, "waveform chip count exceeds its chip_capacity");
    }
    if (law.family == WaveformFamily::stepped_fm &&
        candidate.law.stepped_fm.step_count != law.stepped_fm.step_count)
      return unsupported("a stepped-FM step count change needs a rebuild");
    return success();
  }

  Status Waveform::check_params(const Params& params) const noexcept {
    std::optional<Waveform> candidate;
    return candidate_of(params, candidate);
  }

  void Waveform::swap_state(HostState& state) noexcept {
    std::swap(variant, state.variant);
    std::swap(description, state.description);
    std::swap(law, state.law);
    chip_storage.swap(state.chips);
    param_chips.swap(state.param_chips);
    edge_storage.swap(state.edges);
    step_frequencies_hz.swap(state.step_frequencies_hz);
    step_edges_s.swap(state.step_edges_s);
    std::swap(named, state.named);
    std::swap(authored_capacity, state.authored_capacity);
    std::swap(overridden, state.overridden);
    std::swap(upload_pending, state.upload_pending);
    point_law();
  }

  // The candidate's host state replaces this one's; the device tables keep their pointers and
  // are rewritten by the next collection start. The first replacement since the last
  // collection start keeps the state it replaces, and a replacement whose parameters describe
  // that state (the Session's restore) takes it back as it was.
  Status Waveform::replace_params(const Params& params) noexcept {
    std::optional<Waveform> candidate;
    const Status status = candidate_of(params, candidate);
    if (!is_ok(status)) return status;
    if (!candidate) return failure(StatusCode::internal, "waveform parameter candidate is absent");
    Waveform& next = *candidate;
    if (trial && describes(next, backup)) {
      swap_state(backup);
      backup = {};
      trial = false;
      ++revision;
      return success();
    }
    HostState state;
    try {
      // replace_chips keeps the parameters' chips here without allocating.
      state.param_chips.reserve(next.chip_storage.size());
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "waveform parameter allocation failed");
    }
    state.variant = next.variant;
    state.description = next.description;
    state.law = next.law;
    state.chips = std::move(next.chip_storage);
    state.edges = std::move(next.edge_storage);
    state.step_frequencies_hz = std::move(next.step_frequencies_hz);
    state.step_edges_s = std::move(next.step_edges_s);
    state.named = next.named;
    state.authored_capacity = next.authored_capacity;
    // The device holds this model's tables unless an upload is already pending.
    state.upload_pending =
        prepared && (upload_pending || !same_bits(state.chips, chip_storage) ||
                     !same_bits(state.edges, edge_storage) ||
                     !same_bits(state.step_frequencies_hz, step_frequencies_hz) ||
                     !same_bits(state.step_edges_s, step_edges_s));
    if (!trial) {
      swap_state(backup);
      trial = true;
    }
    swap_state(state);
    ++revision;
    return success();
  }

  // A committed replacement: its tables go to the device, and the state kept for a restore
  // is dropped. The caller guarantees that no earlier work still reads the tables.
  Status Waveform::apply_collection_start(const CollectionStart& /*start*/) noexcept {
    trial = false;
    backup = {};
    if (!upload_pending) return success();
    const Status status = upload_tables();
    if (is_ok(status)) upload_pending = false;
    return status;
  }

  void Waveform::point_law() noexcept {
    if (code_storage.lease().valid()) {
      auto* base = static_cast<unsigned char*>(code_storage.data());
      law.phase_code.chips = reinterpret_cast<c128*>(base);
      law.phase_code.edges_s =
          reinterpret_cast<double*>(base + static_cast<std::size_t>(chip_capacity) * sizeof(c128));
    }
    if (step_storage.lease().valid()) {
      law.stepped_fm.frequencies_hz = static_cast<double*>(step_storage.data());
      law.stepped_fm.edges_s = law.stepped_fm.frequencies_hz + step_frequencies_hz.size();
    }
  }

  // The chips and edges of the code (within the reserved table), or the step frequencies and
  // edges, on the upload stream; waits for the copies.
  Status Waveform::upload_tables() noexcept {
    const auto copy = [&](void* destination, const void* source, std::size_t bytes) noexcept {
      return cuda_status(cudaMemcpyAsync(destination,
                                         source,
                                         bytes,
                                         cudaMemcpyHostToDevice,
                                         upload_stream.handle()));
    };
    Status status = success();
    if (law.family == WaveformFamily::phase_code && code_storage.lease().valid()) {
      const auto capacity = static_cast<std::size_t>(chip_capacity);
      if (chip_storage.size() > capacity || edge_storage.size() != chip_storage.size() + 1)
        return failure(StatusCode::internal, "coded waveform tables exceed their reservation");
      auto* base = static_cast<unsigned char*>(code_storage.data());
      status = copy(base, chip_storage.data(), chip_storage.size() * sizeof(c128));
      if (is_ok(status))
        status = copy(base + capacity * sizeof(c128),
                      edge_storage.data(),
                      edge_storage.size() * sizeof(double));
    } else if (law.family == WaveformFamily::stepped_fm && step_storage.lease().valid()) {
      auto* base = static_cast<double*>(step_storage.data());
      status = copy(base, step_frequencies_hz.data(), step_frequencies_hz.size() * sizeof(double));
      if (is_ok(status))
        status = copy(base + step_frequencies_hz.size(),
                      step_edges_s.data(),
                      step_edges_s.size() * sizeof(double));
    } else {
      return success();
    }
    // Wait even after a failed copy, but report the first error.
    const Status completion = upload_stream.synchronize();
    return is_ok(status) ? completion : status;
  }
}  // namespace curf::scene::detail
