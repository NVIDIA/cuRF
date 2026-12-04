// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Configures the synthesize stage's fast-time, stepped-FD and dechirped engine.
 *
 * Parses the stage's synthesis parameters, checks the bound waveform form and
 * timeline (through IWaveform and ITimeline) at prepare, and allocates the
 * physical-FD weight tables. The kernels and per-block checks live in
 * synthesis_kernels.cu.
 */
#include "synthesis/synthesizer.hpp"

namespace curf::scene::detail {
  // Parse the synthesize stage params. Integer sample hold changes envelope
  // sampling. Intra-pulse velocity (each leg's range rate relative to the
  // transmitter or receiver) adds a Doppler phase within each
  // pulse (fast time) or a growing delay within each ramp (dechirped).
  // direct_path adds a free-space TX-to-RX link (off by default). The TX loss
  // comes from the timeline.
  Synthesizer::Synthesizer(const Params& params, Domain mode) : domain(mode) {
    require(params.kind == ParamKind::object &&
                ((params.value.object.size == 0u) || (params.value.object.data != nullptr)),
            "synthesis parameters must be an object");
    for (std::size_t i = 0; i < params.value.object.size; ++i) {
      const ParamEntry& field = params.value.object.data[i];
      const bool allowed = equal(field.name, "motion") || equal(field.name, "sum") ||
                           equal(field.name, "direct_path") ||
                           (mode == Domain::fast_time && equal(field.name, "delay_sampling"));
      require(allowed, "synthesis parameter is unknown or not used in this domain");
      for (std::size_t j = 0; j < i; ++j)
        require(!equal(params.value.object.data[j].name, {field.name.data, field.name.size}),
                "duplicate synthesis parameter");
    }

    direct_path = boolean(params, "direct_path");
    require(!direct_path || mode != Domain::fd_stepped,
            "direct propagation requires fast-time or dechirped scalar synthesis");
    if (const Params* value = find(params, "motion")) {
      intra_pulse_velocity = equal(text(*value), "intra_pulse_velocity");
      require(equal(text(*value), "stop_and_hop") ||
                  (mode != Domain::fd_stepped && intra_pulse_velocity),
              "synthesis motion tier is unsupported in this domain");
    }
    if (const Params* value = find(params, "delay_sampling"))
      integer_sample_hold = equal(text(*value), "integer_sample_hold");
  }

  // Physical FD needs one c64[sample_count] weight table for the whole run
  // and, for a sampled form, the f64[sample_count] frequencies its spectrum()
  // reads; ideal FD and the other domains need none.
  std::array<std::size_t, 2> Synthesizer::fd_table_bytes() const noexcept {
    if (domain != Domain::fd_stepped || !waveform || !timeline ||
        form.family == WaveformFamily::ideal_fd)
      return {0, 0};
    const auto samples = static_cast<std::size_t>(timing.sample_count);
    return {samples * sizeof(c64),
            form.family == WaveformFamily::sampled ? samples * sizeof(double) : 0};
  }

  // Dechirped synthesis needs an FMCW form for every waveform ID (at most
  // two, one support); the other domains read ID zero and refuse FMCW.
  Status Synthesizer::bind_waveform(const IWaveform& model) noexcept {
    if (prepared || (waveform && waveform != &model))
      return invalid("synthesis waveform binding must precede prepare");
    WaveformForm value{};
    Status status = waveform_form(model, false, value);
    if (!is_ok(status)) return status;
    if ((domain == Domain::dechirped) != (value.family == WaveformFamily::fmcw))
      return unsupported(
          domain == Domain::dechirped
              ? "dechirped synthesis needs an FMCW waveform form (WaveformForm::fmcw)"
              : "an FMCW waveform form needs dechirped synthesis");
    if (domain == Domain::dechirped) {
      const std::int32_t count = model.count();
      if (count < 1 || count > static_cast<std::int32_t>(ramp_laws.size()))
        return unsupported("dechirped synthesis supports one or two FMCW ramp laws");
      for (std::int32_t id = 0; id < count; ++id) {
        WaveformForm ramp{};
        status = model.form(static_cast<std::uint32_t>(id), ramp);
        if (is_ok(status)) status = check_form(ramp, false);
        if (!is_ok(status)) return status;
        if (ramp.family != WaveformFamily::fmcw || ramp.support_end_s != value.support_end_s)
          return unsupported("dechirped synthesis needs FMCW ramp laws with one support");
        ramp_laws[id] = ramp.fmcw;
      }
      ramp_law_count = count;
      ramp_duration_s = value.support_end_s;
    }
    waveform = &model;
    form = value;
    return success();
  }

  Status Synthesizer::bind_timeline(const ITimeline& model) noexcept {
    if (prepared || (timeline && timeline != &model))
      return invalid("synthesis timeline binding must precede prepare");
    TimelineDescription value{};
    Status status = radio::checked_description(model, value);
    if (is_ok(status) && (value.lookback_s > 0 || value.ddm_transmitters))
      status = history_rows.reserve(static_cast<std::int32_t>(kMaximumHistory));
    if (!is_ok(status)) return status;
    timeline = &model;
    timing = value;
    tx_loss = value.tx_loss;
    return success();
  }

  namespace {
    // Equal values, NaN included (a value is never replaced by itself as a change).
    bool same_value(double a, double b) noexcept { return a == b || (a != a && b != b); }

    // Whether two forms have the same scalars: the header and the family's law, without the
    // device tables (same-count chips or steps rewritten in place keep their pointers and
    // scalars).
    bool same_scalars(const WaveformForm& a, const WaveformForm& b) noexcept {
      if (a.family != b.family || !same_value(a.sample_origin_s, b.sample_origin_s) ||
          !same_value(a.support_end_s, b.support_end_s) || !same_value(a.energy_s, b.energy_s) ||
          !same_value(a.bandwidth_hz, b.bandwidth_hz))
        return false;
      switch (a.family) {
        case WaveformFamily::lfm:
          return same_value(a.lfm.duration_s, b.lfm.duration_s) &&
                 same_value(a.lfm.bandwidth_hz, b.lfm.bandwidth_hz) &&
                 same_value(a.lfm.slope_hz_per_s, b.lfm.slope_hz_per_s);
        case WaveformFamily::gaussian:
          return same_value(a.gaussian.sigma_s, b.gaussian.sigma_s) &&
                 same_value(a.gaussian.support_sigma, b.gaussian.support_sigma);
        case WaveformFamily::rectangular:
          return same_value(a.rectangular.duration_s, b.rectangular.duration_s);
        case WaveformFamily::phase_code:
          return a.phase_code.count == b.phase_code.count &&
                 same_value(a.phase_code.chip_duration_s, b.phase_code.chip_duration_s);
        case WaveformFamily::stepped_fm:
          return a.stepped_fm.step_count == b.stepped_fm.step_count &&
                 a.stepped_fm.samples_per_step == b.stepped_fm.samples_per_step &&
                 a.stepped_fm.total_samples == b.stepped_fm.total_samples &&
                 same_value(a.stepped_fm.sample_rate_hz, b.stepped_fm.sample_rate_hz);
        case WaveformFamily::sampled:
          return same_value(a.sampled.rate_hz, b.sampled.rate_hz) &&
                 same_value(a.sampled.origin_s, b.sampled.origin_s) &&
                 a.sampled.count == b.sampled.count;
        case WaveformFamily::fmcw:
          return same_value(a.fmcw.initial_frequency_hz, b.fmcw.initial_frequency_hz) &&
                 same_value(a.fmcw.slope_hz_per_s, b.fmcw.slope_hz_per_s) &&
                 same_value(a.fmcw.anchor_fraction, b.fmcw.anchor_fraction) &&
                 a.fmcw.final_up_bridge == b.fmcw.final_up_bridge &&
                 same_value(a.fmcw.bridge_start_s, b.fmcw.bridge_start_s) &&
                 same_value(a.fmcw.bridge_slope_hz_per_s, b.fmcw.bridge_slope_hz_per_s) &&
                 same_value(a.fmcw.author_sample_rate_hz, b.fmcw.author_sample_rate_hz);
        case WaveformFamily::ideal_fd:
          return true;
      }
      return true;
    }
  }  // namespace

  // A replacement keeps the family (the scratch, the recurrence and the
  // domain check follow it). Outside fast time prepare derives more than the
  // FD tables from the form (their scale and the stage's noise bandwidth
  // from the support and the energy, the LFM quadrature panels from the slope
  // and bandwidth, the spectrum work from the chip or step count), so there
  // the form may not change at all. In fast time every block reads the form,
  // and the history check and its pass count read the support from `form`,
  // which the collection start replaces. A form equal to the bound one is
  // refused nothing: the causal check of receive history runs only for a
  // support origin that changed, as composition never applied it (point
  // synthesis refuses a non-causal pulse with history per block).
  Status Synthesizer::next_form(WaveformForm& out) const noexcept {
    if (!waveform) return invalid("synthesis has no bound waveform");
    WaveformForm value{};
    const Status status =
        waveform_form(*waveform, prepared && form.family != WaveformFamily::ideal_fd, value);
    if (!is_ok(status)) return status;
    if (value.family != form.family)
      return unsupported("synthesis is composed for the waveform family it was bound with");
    if (domain != Domain::fast_time && !same_scalars(value, form))
      return unsupported("the waveform's form changes in place in fast time only");
    if (receive_history() && !same_value(value.sample_origin_s, form.sample_origin_s) &&
        value.sample_origin_s < 0)
      return unsupported("PD history requires a causal waveform");
    out = value;
    return success();
  }

  // The family and header must not change after binding, other than at a
  // collection start (next_form); the device tables exist only once the
  // waveform is prepared.
  Status Synthesizer::device_form(WaveformForm& out) const noexcept {
    if (!waveform) return invalid("synthesis has no bound waveform");
    WaveformForm value{};
    const Status status = waveform_form(*waveform, form.family != WaveformFamily::ideal_fd, value);
    if (!is_ok(status)) return status;
    if (value.family != form.family || value.sample_origin_s != form.sample_origin_s ||
        value.support_end_s != form.support_end_s || value.energy_s != form.energy_s)
      return invalid("waveform form changed after binding");
    out = value;
    return success();
  }

  // Check the bindings and domain, size the physical-FD weights and copy up
  // to eight oscillator references. With direct_path, also copy the cache
  // anchor.
  Status Synthesizer::prepare(const RunContext& run) noexcept {
    if (prepared || !waveform || !timeline)
      return invalid("synthesizer needs its setup waveform and timeline bindings");
    Status status = check_run_context(run);
    if (!is_ok(status)) return status;
    if (timing.domain != domain) return unsupported("synthesizer/timeline domain differs");
    if (domain == Domain::dechirped && !timing.constant_carrier)
      return unsupported(
          "dechirped synthesis needs a timeline with one RF start frequency (constant_carrier)");
    if ((domain == Domain::fast_time && form.family == WaveformFamily::ideal_fd) ||
        (domain == Domain::fd_stepped && form.family == WaveformFamily::gaussian))
      return unsupported("waveform and signal domain differ");

    if (domain == Domain::fd_stepped && form.family != WaveformFamily::ideal_fd) {
      status = fd_scales(timing, form.energy_s, fd_scale_s, fd_observation_s);
      if (!is_ok(status)) return status;

      // A large support origin can round distinct endpoints to the same
      // double, and the analytic integrals use the authored duration, so
      // check both widths.
      const double nominal_duration = waveform->describe(0).duration_s;
      const double duration = form.support_end_s - form.sample_origin_s;
      if (!std::isfinite(duration) || duration <= 0 || !std::isfinite(nominal_duration) ||
          nominal_duration <= 0)
        return invalid("physical FD waveform support width is not representable");
      const double weight_bound = std::max(duration, nominal_duration) / fd_scale_s;
      if (!std::isfinite(weight_bound) || weight_bound > std::numeric_limits<float>::max())
        return invalid("normalized FD waveform exceeds c64 representation");

      // Baseband frequency offsets nu = f - fc at both ends of the RF grid.
      const double nu0 = timing.axis0 - timing.carrier_hz;
      const double nu1 = timing.axis0 +
                         static_cast<double>(timing.sample_count - 1) * timing.axis_step -
                         timing.carrier_hz;
      const double largest_time =
          std::max(std::abs(form.sample_origin_s), std::abs(form.support_end_s));
      const double largest_offset = std::max(std::abs(nu0), std::abs(nu1));
      if (!std::isfinite((2 * kPi * largest_offset) * largest_time))
        return invalid("physical FD Fourier phase exceeds finite arithmetic");

      // Spectrum work per RF sample: quadrature nodes for LFM, chips or steps.
      std::int64_t terms = 1;
      if (form.family == WaveformFamily::lfm) {
        // The phase rate slope*t - B/2 - nu (cycles/s) peaks at a corner of
        // the (t, nu) rectangle. Panels are sized so the phase changes by at
        // most 1/8 cycle each; every panel uses 16 quadrature nodes.
        double rate = 0;
        for (const double time : {form.sample_origin_s, form.support_end_s})
          for (const double nu : {nu0, nu1})
            rate = std::max(
                rate,
                std::abs(form.lfm.slope_hz_per_s * time - 0.5 * form.lfm.bandwidth_hz - nu));
        const double panels = std::max(1.0, std::ceil(8 * rate * duration));
        if (!std::isfinite(panels) ||
            static_cast<long double>(panels) >
                static_cast<long double>(INT64_MAX / 16 / timing.sample_count))
          return invalid("FD quadrature work exceeds int64 representation");
        fd_panel_count = static_cast<std::int64_t>(panels);
        if (!(duration / static_cast<double>(fd_panel_count) > 0) ||
            !std::isfinite((0.5 * form.lfm.slope_hz_per_s * largest_time) * largest_time))
          return invalid("FD chirp integration phase/width is not representable");
        terms = 16 * fd_panel_count;
      } else if (form.family == WaveformFamily::phase_code)
        terms = form.phase_code.count;
      else if (form.family == WaveformFamily::stepped_fm)
        terms = form.stepped_fm.step_count;
      if (terms < 1 || terms > INT64_MAX / timing.sample_count)
        return invalid("FD spectrum work exceeds int64 representation");
      fd_work = terms * timing.sample_count;

      const std::int64_t shape[] = {timing.sample_count};
      status = prepare_tensor(run, DType::c64, Device::cuda, shape, fd_weight_storage);
      if (is_ok(status) && form.family == WaveformFamily::sampled)
        status = prepare_tensor(run, DType::f64, Device::cuda, shape, fd_frequency_storage);
      AllocationLease lease;
      if (is_ok(status)) status = fd_weight_storage.dense_view(fd_weights, lease);
      if (is_ok(status) && form.family == WaveformFamily::sampled)
        status = fd_frequency_storage.dense_view(fd_frequencies, lease);
      if (!is_ok(status)) return status;
      // The first block fills the weights; prepare has no work budget for it.
    }

    if (direct_path) std::copy_n(run.scene->frame.reference_anchor, 3, cache_anchor.begin());

    if (run.phases->phase_count > 8)
      return failure(StatusCode::work_limit, "point phase table exceeds eight");
    phase_count = static_cast<std::size_t>(run.phases->phase_count);
    std::copy_n(run.phases->phases, phase_count, phases.begin());
    prepared = true;
    return success();
  }

  // A table without a runtime lease (none allocated) needs no record.
  Status Synthesizer::record_table_use(cudaStream_t stream) const noexcept {
    for (const Tensor* table : {&fd_weight_storage, &fd_frequency_storage})
      if (table->lease().valid()) {
        const Status status = table->record_use(stream);
        if (!is_ok(status)) return status;
      }
    return success();
  }
}  // namespace curf::scene::detail
