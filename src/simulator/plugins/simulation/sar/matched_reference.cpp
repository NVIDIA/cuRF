// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Matched-reference model for the FD and TD SAR imagers.
 *
 * The model reserves its tensors at prepare. The image stage seals it once all
 * source models are prepared: the reference comes from the waveform spectrum
 * (FD) or from sampled waveform IQ through the ZOH adapter (TD), and is then
 * immutable. For TD it also carries the current block's pinned history snapshot
 * for the raw writer.
 */
#include <cinttypes>
#include <cstdio>
#include <curf/core/status.hpp>

#include "sar/collection.hpp"
#include "sar/td_transform.cuh"

namespace curf::scene::detail {
  namespace {
    using namespace processing;

    constexpr ParamSchema kLimitSchema =
        integer_schema(0, INT64_MAX, "Finite setup work allowance.");
    constexpr ParamField kLimitFields[] = {required("max_carriers", &kLimitSchema),
                                           required("max_paths", &kLimitSchema),
                                           required("max_bytes", &kLimitSchema)};
    constexpr ParamSchema kLimitsSchema =
        object_schema(kLimitFields,
                      "Setup-only WorkLimits: paths count spectrum nodes/intervals; zero is zero.");
    constexpr ParamField kFields[] = {required("setup_work_limits", &kLimitsSchema)};
    constexpr ParamSchema kSchema =
        object_schema(kFields, "Owned, sealed matched FD SAR reference.");
    constexpr ParamSchema kPositiveCount =
        integer_schema(1, INT32_MAX, "Explicit checked transform count.");
    constexpr ParamSchema kSignedBin =
        integer_schema(INT32_MIN, INT32_MAX, "First signed FFT bin.");
    constexpr ParamSchema kCoordinateSchema{
        .type = ParamType::real,
        .description = param_string("Finite scene-frame coordinate in meters.")};
    constexpr ParamSchema kSrpRowSchema =
        list_schema(&kCoordinateSchema, 3, 3, "Scene-frame xyz in meters.");
    constexpr ParamSchema kSrpSchema =
        list_schema(&kSrpRowSchema,
                    1,
                    INT32_MAX,
                    "One xyz row broadcasts; otherwise one xyz row per receive aperture.");
    constexpr ParamField kTdFields[] = {required("setup_work_limits", &kLimitsSchema),
                                        required("fft_length", &kPositiveCount),
                                        required("first_bin", &kSignedBin),
                                        required("frequency_count", &kPositiveCount),
                                        required("processing_srp_scene_m", &kSrpSchema)};
    constexpr ParamSchema kTdSchema =
        object_schema(kTdFields, "Owned matched finite sampled-ZOH SAR reference.");
    constexpr ModelInfo kMetadata{"curf.simulation.sar.matched_fd",
                                  "ISarImageReference",
                                  1,
                                  0,
                                  0,
                                  ReusePolicy::gpu_complete};
    constexpr ModelInfo kTdMetadata{"curf.simulation.sar.matched_td",
                                    "ISarImageReference",
                                    1,
                                    0,
                                    0,
                                    ReusePolicy::gpu_complete};

    // The bound model pointers and params are borrowed from the Pipeline; the
    // params only until sealing. `signal` is the image input's description,
    // which states the synthesized FD normalization.
    class SarReference final : public IModel {
     public:
      const ITimeline* timeline = nullptr;
      const IWaveform* waveform = nullptr;
      WaveformForm form{};  // Bound form; scalars only.
      SignalDescription signal{};
      const Params* image_params = nullptr;
      // TD only: the model's own params (SRP rows) and a one-row FFT that
      // samples the waveform.
      const Params* reference_params = nullptr;
      SarTdAdapter td_fft;
      // Storage roles: 0/1 device and pinned c64[N] reference coefficients,
      // 4/5 pinned f64[N] frequency and f64[P] pulse windows. TD uses N = K and
      // adds 6/7 pinned f64[K] RF frequencies and noise variances, and 8 pinned
      // f64[P, 3] processing SRPs. FD with a sampled form adds 9, the device
      // f64[N] baseband frequencies its spectrum() reads.
      Storage* storage = nullptr;
      SarImageReferenceProfile profile{};
      WorkLimits limits{};
      bool bound = false, prepared = false, sealed = false;
      // TD views of the current block; the image stage owns their storage.
      SarTdSnapshot snapshot{};
      BlockHeader snapshot_header{};
      bool snapshot_ready = false;
      mutable Status fault = success();

      // Read the setup work limits (zero forbids that work) and, for TD, the
      // FFT bin selection. Throws ParamError on bad params.
      explicit SarReference(const Params& params, bool td = false) {
        const Params& values = get(params, "setup_work_limits");
        limits = {integer(get(values, "max_carriers")),
                  integer(get(values, "max_paths")),
                  integer(get(values, "max_bytes"))};
        require(limits.max_carriers >= 0 && limits.max_paths >= 0 && limits.max_bytes >= 0,
                "SAR setup work limits must be nonnegative");
        if (td) {
          profile.input_law = SarReferenceInputLaw::td_sampled_zoh;
          SarTdTransformProfile& td_profile = profile.td;
          td_profile.fft_length = integer(get(params, "fft_length"));
          td_profile.first_bin = integer(get(params, "first_bin"));
          td_profile.frequency_count = integer(get(params, "frequency_count"));
          require(td_profile.fft_length >= 1 && td_profile.fft_length <= INT32_MAX &&
                      td_profile.frequency_count >= 1 &&
                      td_profile.frequency_count <= td_profile.fft_length &&
                      td_profile.first_bin >= -(td_profile.fft_length / 2) &&
                      td_profile.first_bin <=
                          ((td_profile.fft_length - 1) / 2) - (td_profile.frequency_count - 1),
                  "SAR TD signed bin selection exceeds the explicit FFT");
          reference_params = &params;
        }
      }

      ~SarReference() override { release(storage); }

      ModelInfo info() const noexcept override {
        return profile.input_law == SarReferenceInputLaw::td_sampled_zoh ? kTdMetadata : kMetadata;
      }

      // Keep the first failure; a failed model never seals or accepts more use.
      Status fail(Status value) const noexcept {
        if (is_ok(fault)) fault = value;
        return fault;
      }

      // Reserve the reference tensors. TD also prepares the one-row FFT, which
      // charges these tensors to the setup limits. The waveform is sampled
      // later, at seal, once every source model is prepared.
      Status prepare(const RunContext& run) noexcept override {
        if (!bound || prepared || storage) return invalid("SAR reference prepare state differs");
        Status status = check_run_context(run);
        if (is_ok(status)) status = make_storage(run, storage);
        const bool td = profile.input_law == SarReferenceInputLaw::td_sampled_zoh;
        const std::int64_t frequency_count =
            td ? profile.td.frequency_count : profile.signal.timeline->sample_count;
        const auto pulse_count =
            static_cast<std::int32_t>(profile.signal.timeline->planned_windows);
        if (is_ok(status))
          status = storage->allocate(run, 0, DType::c64, Device::cuda, {frequency_count});
        if (is_ok(status))
          status = storage->allocate(run, 1, DType::c64, Device::host_pinned, {frequency_count});
        if (is_ok(status))
          status = storage->allocate(run, 4, DType::f64, Device::host_pinned, {frequency_count});
        if (is_ok(status))
          status = storage->allocate(run, 5, DType::f64, Device::host_pinned, {pulse_count});
        if (td && is_ok(status))
          status = storage->allocate(run, 6, DType::f64, Device::host_pinned, {frequency_count});
        if (td && is_ok(status))
          status = storage->allocate(run, 7, DType::f64, Device::host_pinned, {frequency_count});
        if (td && is_ok(status))
          status = storage->allocate(run, 8, DType::f64, Device::host_pinned, {pulse_count, 3});
        if (!td && form.family == WaveformFamily::sampled && is_ok(status))
          status = storage->allocate(run, 9, DType::f64, Device::cuda, {frequency_count});

        if (td && is_ok(status)) {
          // 40 bytes per bin (roles 0, 1, 4, 6, 7), 32 per pulse (roles 5, 8)
          // and two passes per bin, all charged on top of the FFT's own work.
          const auto bins = static_cast<std::uint64_t>(frequency_count),
                     pulses = static_cast<std::uint64_t>(pulse_count);
          if (bins > INT64_MAX / 40 || pulses > INT64_MAX / 32 ||
              bins * 40 > INT64_MAX - pulses * 32 || bins > INT64_MAX / 2)
            status = invalid("SAR TD reference setup storage exceeds int64");
          else
            status = td_fft.prepare(run,
                                    storage->stream,
                                    profile.td.reference_samples,
                                    profile.td.fft_length,
                                    1,
                                    &limits,
                                    static_cast<std::int64_t>(2 * bins),
                                    static_cast<std::int64_t>(40 * bins + 32 * pulses));
        }
        if (!is_ok(status)) return fail(status);
        profile.run_id = run.run_id;
        prepared = true;
        return success();
      }

      // FD setup work: the same uniform-grid panel count synthesis uses
      // (16-point panels over the LFM phase-rate bound), the number of
      // evaluations (one per frequency for a sampled form's spectrum()) and the
      // reference bytes, checked against limits.
      Status work(std::int64_t& panels,
                  std::int64_t& evaluations,
                  std::int64_t& bytes) const noexcept {
        const radio::TimelineRows& timing = *profile.signal.timeline;
        const double duration_s = form.support_end_s - form.sample_origin_s;
        if (!std::isfinite(duration_s) || duration_s <= 0)
          return invalid("SAR reference waveform support differs");

        panels = 1;
        std::int64_t terms = 1;
        if (form.family == WaveformFamily::lfm) {
          const double first_offset_hz = timing.axis0 - timing.carrier_hz;
          const double last_offset_hz =
              timing.axis0 + static_cast<double>(timing.sample_count - 1) * timing.axis_step -
              timing.carrier_hz;
          if (!std::isfinite(first_offset_hz) || !std::isfinite(last_offset_hz))
            return invalid("SAR reference frequency endpoint overflows");
          double rate = 0;
          for (const double time_s : {form.sample_origin_s, form.support_end_s})
            for (const double offset_hz : {first_offset_hz, last_offset_hz}) {
              const double value = std::abs(form.lfm.slope_hz_per_s * time_s -
                                            0.5 * form.lfm.bandwidth_hz - offset_hz);
              if (!std::isfinite(value)) return invalid("SAR LFM phase bound overflows");
              rate = std::max(rate, value);
            }
          const double count = std::max(1.0, std::ceil(8 * rate * duration_s));
          if (!std::isfinite(count) ||
              static_cast<long double>(count) >
                  static_cast<long double>(INT64_MAX / 16 / timing.sample_count))
            return invalid("SAR quadrature work exceeds int64");
          panels = static_cast<std::int64_t>(count);
          terms = 16 * panels;
        } else if (form.family == WaveformFamily::phase_code)
          terms = form.phase_code.count;
        else if (form.family == WaveformFamily::stepped_fm)
          terms = form.stepped_fm.step_count;
        if (terms < 1 || terms > INT64_MAX / timing.sample_count)
          return invalid("SAR reference work exceeds int64");
        evaluations = terms * timing.sample_count;

        // Device and pinned c64 reference plus the pinned windows (and the
        // spectrum frequencies of a sampled form). The imager accounts its
        // own device window copies.
        const std::size_t per_frequency =
            2 * sizeof(c64) + sizeof(double) +
            (form.family == WaveformFamily::sampled ? sizeof(double) : 0);
        constexpr std::size_t per_pulse = sizeof(double);
        if (static_cast<std::uint64_t>(timing.sample_count) > INT64_MAX / per_frequency ||
            static_cast<std::uint64_t>(timing.planned_windows) > INT64_MAX / per_pulse)
          return invalid("SAR reference bytes exceed int64");
        const std::size_t frequency_bytes =
            static_cast<std::int64_t>(timing.sample_count) * per_frequency;
        const std::size_t pulse_bytes =
            static_cast<std::int64_t>(timing.planned_windows) * per_pulse;
        if (frequency_bytes > static_cast<std::uint64_t>(INT64_MAX) - pulse_bytes)
          return invalid("SAR reference byte sum exceeds int64");
        bytes = static_cast<std::int64_t>(frequency_bytes + pulse_bytes);
        if (evaluations > limits.max_paths || bytes > limits.max_bytes) {
          // The text gives the numbers a user needs. It lives in a thread-local buffer, which
          // the caller's thread copies on return (the executor keeps a copy of a failure's
          // text). Only an exceeded limit is named: an authored scenario key also replaces
          // that executor default, so a minimum for the other one would lower it.
          const bool paths_over = evaluations > limits.max_paths;
          const bool bytes_over = bytes > limits.max_bytes;
          const char* key = paths_over && bytes_over ? "max_paths and max_bytes"
                            : paths_over             ? "max_paths"
                                                     : "max_bytes";
          thread_local char text[512];
          std::snprintf(text,
                        sizeof text,
                        "SAR reference setup needs %" PRId64 " paths (limit %" PRId64
                        ") and %" PRId64 " bytes (limit %" PRId64
                        "); raise %s to at least the need: "
                        "execution.work_limits in a scenario, "
                        "models.<reference>.params.setup_work_limits in a pipeline",
                        evaluations,
                        limits.max_paths,
                        bytes,
                        limits.max_bytes,
                        key);
          return failure(StatusCode::work_limit, text);
        }
        return check_work_limits(limits, 0, evaluations, bytes);
      }
    };

    // Check that the bound models and the described input signal still form
    // the law the reference was sealed for: the signal's FD normalization
    // must be the one the timeline and waveform give. A matching signal noise
    // power alone cannot prove it. Direct FD needs circular, IQ-balanced,
    // DC-free input with no time-domain controls. TD keeps the controls and
    // IQ/DC; nonzero TD noise also needs circular, unblanked input and F == Ns.
    // Receiver gain and residual phase stay in the samples; no receiver
    // calibration is undone here.
    Status source_law(const SarReference& value) noexcept {
      const SarImageReferenceProfile& profile = value.profile;
      const bool td = profile.input_law == SarReferenceInputLaw::td_sampled_zoh;
      if (!value.waveform || !value.timeline ||
          value.signal.fd_fourier_scale_s != profile.signal.fd_fourier_scale_s ||
          value.signal.fd_noise_interval_s != profile.signal.fd_noise_interval_s ||
          profile.signal.product !=
              (td ? SignalProduct::received_td_iq : SignalProduct::normalized_waveform_fd_response))
        return unsupported("SAR requires its actual physical source/waveform/timeline");
      const SignalDescription& signal = value.signal;
      if (signal.domain != (td ? Domain::fast_time : Domain::fd_stepped) ||
          signal.unit != SampleUnit::sqrt_w || signal.dtype != DType::c64 ||
          (!td && (!signal.proper_noise || !signal.complex_linear || !signal.dc_free)) ||
          !std::isfinite(signal.noise_power) || signal.noise_power != profile.output_noise_power_w)
        return unsupported("SAR receiver is not the admitted proper uniform FD law");
      if (!td && (signal.gate_enabled || signal.blank_count))
        return unsupported("SAR direct FD rejects time-domain controls");
      // Only an unblanked F == Ns unitary DFT keeps proper noise bins
      // independent, so nonzero TD noise requires it. Gate and DC are
      // deterministic and do not affect the noise.
      if (td && profile.output_noise_power_w > 0 &&
          (!signal.proper_noise || signal.blank_count ||
           profile.td.fft_length != profile.td.input_samples))
        return unsupported("SAR TD noisy transform requires proper unblanked F==Ns input");
      return success();
    }

    // Physical-FD noise is defined on the clock-corrected SRP observation
    // interval of length 1/df starting at TOA1 + support origin. An echo with
    // support width L and delays in [TOA1, TOA2] fits only when
    // L + TOA2 - TOA1 <= 1/df. Ideal FD and noise-free input are not checked.
    // Host check on validated pinned rows; writes nothing.
    Status fd_noise_support(const SarReference& value, const PulseBlock& pulse) noexcept {
      if (!value.waveform || value.form.family == WaveformFamily::ideal_fd ||
          value.signal.noise_power <= 0 || !(pulse.header.presence & kHasSarGroup))
        return success();

      const WaveformForm& waveform = value.form;
      const double width = waveform.support_end_s - waveform.sample_origin_s;
      for (std::int32_t i = 0; i < pulse.header.window_count; ++i) {
        const double begin = static_cast<const double*>(pulse.sar.TOA1.data)[i];
        const double end = static_cast<const double*>(pulse.sar.TOA2.data)[i];
        const double spacing_hz = static_cast<const double*>(pulse.windows.SCSS.data)[i];
        const double interval = 1 / spacing_hz;
        const double observation_begin = begin + waveform.sample_origin_s;
        const double observation_end = observation_begin + interval;
        if (!std::isfinite(width) || width <= 0 || !std::isfinite(begin) || !std::isfinite(end) ||
            end < begin || !std::isfinite(interval) || interval <= 0 ||
            !std::isfinite(width + (end - begin)) || width + (end - begin) > interval ||
            !std::isfinite(observation_begin) || !std::isfinite(observation_end))
          return unsupported("physical FD noise requires complete echo support within 1/df");
      }
      return success();
    }
  }  // namespace

  // Runs before model preparation. The reference must be this plugin's own
  // model; the timeline and waveform are read through their interfaces. The
  // TD branch also fixes the sampled-reference grid.
  Status bind_sar_reference(IModel& model,
                            const ITimeline& timeline,
                            const IWaveform& waveform,
                            const SignalDescription& signal,
                            const Params& params) noexcept {
    auto* value = dynamic_cast<SarReference*>(&model);
    if (!value) return unsupported("SAR reference needs the installed reference model");
    if (value->bound || value->prepared) return invalid("SAR reference can bind one image only");

    std::shared_ptr<radio::TimelineRows> rows;
    try {
      rows = std::make_shared<radio::TimelineRows>();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "SAR reference timeline rows allocation failed");
    }
    WaveformForm form{};
    Status status = radio::timeline_rows(timeline, *rows);
    if (is_ok(status)) status = waveform_form(waveform, false, form);
    if (!is_ok(status)) return status;
    const radio::TimelineRows& timing = *rows;
    const bool td = value->profile.input_law == SarReferenceInputLaw::td_sampled_zoh;
    if (timing.domain != (td ? Domain::fast_time : Domain::fd_stepped) || timing.sample_count < 1 ||
        timing.planned_windows < 1)
      return invalid("SAR reference requires finite FD acquisition counts");
    value->timeline = &timeline;
    value->waveform = &waveform;
    value->form = form;
    value->signal = signal;
    value->image_params = &params;
    value->profile.signal.timeline = rows;

    if (td) {
      SarTdTransformProfile& td_profile = value->profile.td;
      td_profile.input_samples = timing.sample_count;
      td_profile.sample_interval_s = timing.axis_step;
      td_profile.reference_origin_s = form.sample_origin_s;
      const WaveformForm::SteppedFm& stepped = form.stepped_fm;
      td_profile.reference_uses_author_grid = form.family == WaveformFamily::stepped_fm &&
                                              timing.axis_step == 1 / stepped.sample_rate_hz;
      // When dt matches, keep the stepped-FM authored rate and sample count:
      // recomputing fs = 1/dt can move the rate by one ULP and shift tone
      // boundaries. Other families sample at the native dt.
      td_profile.reference_sample_rate_hz =
          td_profile.reference_uses_author_grid ? stepped.sample_rate_hz : 1 / timing.axis_step;
      if (td_profile.reference_uses_author_grid)
        td_profile.reference_samples = stepped.total_samples;
      else {
        const double support = (form.support_end_s - form.sample_origin_s) / timing.axis_step;
        if (!std::isfinite(support) || support <= 0 || support > INT32_MAX)
          return invalid("SAR TD reference sample count is not representable");
        // Snap only roundoff near an integral sample count. The Gaussian
        // envelope includes its end sample, so its support must be aligned;
        // half-open pulse families exclude it.
        const double nearest = std::round(support);
        const double tolerance =
            8 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(support));
        const double snapped = std::abs(support - nearest) <= tolerance ? nearest : support;
        td_profile.reference_samples = static_cast<std::int64_t>(std::ceil(snapped));
        if (form.family == WaveformFamily::gaussian) {
          if (std::abs(support - nearest) > tolerance)
            return invalid("SAR TD Gaussian support endpoints are off the sample grid");
          ++td_profile.reference_samples;
        }
      }
      if (td_profile.reference_samples < 1 || td_profile.reference_samples > INT32_MAX ||
          td_profile.fft_length < std::max(td_profile.input_samples, td_profile.reference_samples))
        return invalid("SAR TD FFT must contain the native window and complete sampled reference");
      const long double period =
          static_cast<long double>(td_profile.fft_length) * td_profile.sample_interval_s;
      td_profile.frequency_step_hz =
          1 / (static_cast<double>(td_profile.fft_length) * td_profile.sample_interval_s);
      td_profile.frequency0_hz = timing.carrier_hz + static_cast<double>(td_profile.first_bin) *
                                                         td_profile.frequency_step_hz;
      const double end =
          td_profile.frequency0_hz +
          static_cast<double>(td_profile.frequency_count - 1) * td_profile.frequency_step_hz;
      if (!std::isfinite(period) || period <= 0 || !std::isfinite(td_profile.frequency_step_hz) ||
          td_profile.frequency_step_hz <= 0 || !std::isfinite(td_profile.frequency0_hz) ||
          td_profile.frequency0_hz <= 0 || !std::isfinite(end) || end <= 0 ||
          !std::isfinite(td_profile.reference_sample_rate_hz) ||
          td_profile.reference_sample_rate_hz <= 0)
        return invalid("SAR TD RF grid/period is not representable");
    }
    value->bound = true;
    return success();
  }

  // Check the prepared providers, fill the weights and reference coefficients
  // (waveform spectrum for FD, sampled ZOH transform for TD), wait for the
  // readback and compute the normalization. Nothing is published until every
  // check passes. Setup only.
  Status seal_sar_reference(IModel& model, const RunContext& run) noexcept {
    auto* value = dynamic_cast<SarReference*>(&model);
    if (!value || !value->prepared || value->sealed || !value->image_params)
      return invalid("SAR reference seal state differs");
    if (!is_ok(value->fault)) return value->fault;
    SarImageReferenceProfile& profile = value->profile;

    Status status = check_run_context(run);
    if (is_ok(status) && run.run_id != profile.run_id)
      status = invalid("SAR reference run differs");
    if (is_ok(status))
      status = scene::signal_reference_profile(*value->timeline,
                                               *value->waveform,
                                               *run.phases,
                                               profile.signal);
    if (is_ok(status)) profile.output_noise_power_w = value->signal.noise_power;
    if (is_ok(status)) status = source_law(*value);
    const bool td = profile.input_law == SarReferenceInputLaw::td_sampled_zoh;
    std::int64_t panels = 0, evaluations = 0, bytes = 0;
    if (is_ok(status) && !td) status = value->work(panels, evaluations, bytes);
    if (!is_ok(status)) return value->fail(status);

    // Windows, normalization ID and TD processing SRPs from the params.
    const std::int64_t frequency_count =
        td ? profile.td.frequency_count : profile.signal.timeline->sample_count;
    const auto pulse_count = static_cast<std::int32_t>(profile.signal.timeline->planned_windows);
    auto* frequency_weights = static_cast<double*>(value->storage->data(4));
    auto* pulse_weights = static_cast<double*>(value->storage->data(5));
    try {
      weights(*value->image_params,
              "frequency_window",
              "frequency_weights",
              frequency_count,
              frequency_weights);
      weights(*value->image_params, "pulse_window", "pulse_weights", pulse_count, pulse_weights);
      identifier(text(get(*value->image_params, "normalization_id")), profile.normalization_id);
      if (td) {
        const ParamList rows =
            list(get(*value->reference_params, "processing_srp_scene_m"), 1, INT32_MAX);
        // One row broadcasts to every pulse; otherwise one row per pulse.
        require(rows.size == 1 || rows.size == static_cast<std::size_t>(pulse_count),
                "SAR TD processing SRP requires one xyz or one row per aperture");
        auto* positions = static_cast<double*>(value->storage->data(8));
        for (std::int32_t row = 0; row < pulse_count; ++row) {
          const ParamList xyz = list(rows.data[rows.size == 1 ? 0 : row], 3, 3);
          for (int axis = 0; axis < 3; ++axis)
            positions[3 * static_cast<std::size_t>(row) + axis] = number(xyz.data[axis]);
        }
      }
    } catch (const ParamError& error) {
      return value->fail(invalid(error.message));
    } catch (...) {
      return value->fail(failure(StatusCode::internal, "SAR reference windows failed"));
    }

    TensorView device_weights{};
    status = value->storage->view(0, device_weights);
    const cudaStream_t stream = value->storage->stream.handle();
    if (is_ok(status)) status = value->storage->use(stream);
    const ExecCtx setup{stream, run.device, run.alloc, {}, {}, &value->limits};
    const radio::TimelineRows& timing = *profile.signal.timeline;
    if (is_ok(status) && !td) {
      // Exact forms use their closed-form transforms; a sampled form calls
      // the waveform's spectrum() with the role-9 frequencies.
      WaveformForm device_form{};
      TensorView frequencies{};
      status = waveform_form(*value->waveform, true, device_form);
      if (is_ok(status) && device_form.family == WaveformFamily::sampled)
        status = value->storage->view(9, frequencies);
      if (is_ok(status))
        status = form_grid_spectrum(*value->waveform,
                                    device_form,
                                    timing.axis0,
                                    timing.axis_step,
                                    timing.carrier_hz,
                                    profile.signal.fd_fourier_scale_s,
                                    panels,
                                    frequencies,
                                    device_weights,
                                    setup);
    }
    if (is_ok(status) && !td)
      status = cuda_status(cudaMemcpyAsync(value->storage->data(1),
                                           device_weights.data,
                                           static_cast<std::size_t>(frequency_count) * sizeof(c64),
                                           cudaMemcpyDeviceToHost,
                                           stream));
    if (is_ok(status) && !td) status = value->storage->synchronize();
    if (is_ok(status) && td) {
      TensorView host_weights{};
      status = value->storage->view(1, host_weights);
      if (is_ok(status))
        status = value->td_fft.reference(*value->waveform,
                                         profile.td,
                                         device_weights,
                                         host_weights,
                                         setup);
      if (is_ok(status)) {
        auto* rf_hz = static_cast<double*>(value->storage->data(6));
        auto* noise_power_w = static_cast<double*>(value->storage->data(7));
        profile.td.proper_noise_qualified = value->signal.proper_noise &&
                                            (value->signal.blank_count == 0u) &&
                                            profile.td.fft_length == profile.td.input_samples;
        // With proper white input noise of variance sigma2 and F == Ns the
        // selected bins stay independent, with variance
        // v[k] = sigma2*Ns*(dt/Tref)^2*sinc(pi*nu[k]*dt)^2. Other noisy cases
        // were already rejected by source_law.
        for (std::int64_t i = 0; i < frequency_count && is_ok(status); ++i) {
          const double frequency_hz =
              static_cast<double>(profile.td.first_bin + i) * profile.td.frequency_step_hz;
          rf_hz[i] =
              profile.td.frequency0_hz + static_cast<double>(i) * profile.td.frequency_step_hz;
          const double x = kPi * frequency_hz * profile.td.sample_interval_s;
          const double sinc = x == 0 ? 1 : std::sin(x) / x;
          const double factor = profile.td.sample_interval_s / profile.td.fourier_scale_s;
          noise_power_w[i] = profile.output_noise_power_w *
                             static_cast<double>(profile.td.input_samples) * factor * factor *
                             sinc * sinc;
          if (!std::isfinite(noise_power_w[i]) || noise_power_w[i] < 0)
            status = invalid("SAR TD transformed noise variance overflows");
        }
      }
    }
    if (!is_ok(status)) return value->fail(status);

    // Normalize with the rounded c64 reference w actually used by the imager:
    // D = (sum_p a[p]) * sum_k b[k]*|w[k]|^2 sets the full-aperture amplitude.
    // The noise energy is sum_k b[k]^2*|w[k]|^2, times v[k] for TD; FD applies
    // its common input variance later. A spectral null contributes zero.
    const c64* reference = static_cast<const c64*>(value->storage->data(1));
    double pulse_weight_sum = 0, weighted_power_sum = 0, noise_energy = 0;
    for (std::int32_t i = 0; i < pulse_count; ++i) pulse_weight_sum += pulse_weights[i];
    for (std::int32_t i = 0; i < frequency_count; ++i) {
      const double real_part = reference[i].real(), imag_part = reference[i].imag(),
                   power = real_part * real_part + imag_part * imag_part;
      if (!std::isfinite(power)) return value->fail(invalid("SAR reference spectrum is nonfinite"));
      weighted_power_sum += frequency_weights[i] * power;
      noise_energy += frequency_weights[i] * frequency_weights[i] * power *
                      (td ? static_cast<const double*>(value->storage->data(7))[i] : 1);
    }
    profile.denominator = pulse_weight_sum * weighted_power_sum;
    profile.sum_scale = 1 / profile.denominator;
    profile.frequency_noise_energy = noise_energy;
    if (!std::isfinite(profile.denominator) || profile.denominator <= 0 ||
        !std::isfinite(profile.sum_scale) || profile.sum_scale <= 0 || !std::isfinite(noise_energy))
      return value->fail(invalid("SAR matched normalization is zero or nonfinite"));

    status = value->storage->view(1, profile.waveform_weights);
    if (is_ok(status)) status = value->storage->view(4, profile.frequency_weights);
    if (is_ok(status)) status = value->storage->view(5, profile.pulse_weights);
    if (td && is_ok(status)) status = value->storage->view(6, profile.td.rf_frequencies_hz);
    if (td && is_ok(status)) status = value->storage->view(7, profile.td.frequency_noise_power_w);
    if (td && is_ok(status)) status = value->storage->view(8, profile.td.processing_srp_scene_m);
    if (td && is_ok(status)) status = value->td_fft.sampled_reference(profile.td.sampled_reference);
    if (!is_ok(status)) return value->fail(status);
    value->image_params = nullptr;
    value->reference_params = nullptr;
    value->sealed = true;
    return success();
  }

  Status use_sar_reference(const IModel& model, cudaStream_t stream, TensorView& out) noexcept {
    const auto* value = dynamic_cast<const SarReference*>(&model);
    if (!value || !value->sealed) return invalid("SAR reference is not sealed");
    if (!is_ok(value->fault)) return value->fault;
    Status status = value->storage->use(stream);
    return is_ok(status) ? value->storage->view(0, out) : value->fail(status);
  }

  Status configured_sar_td_transform(const IModel& model, SarTdTransformProfile& out) noexcept {
    const auto* value = dynamic_cast<const SarReference*>(&model);
    if (!value || !value->bound || value->profile.input_law != SarReferenceInputLaw::td_sampled_zoh)
      return invalid("SAR TD reference configuration is absent");
    out = value->profile.td;
    return success();
  }

  void invalidate_sar_td_snapshot(IModel& model) noexcept {
    auto* value = dynamic_cast<SarReference*>(&model);
    if (value) {
      value->snapshot_ready = false;
      value->snapshot = {};
    }
  }

  // Check the block's collection identity and the pinned [W, K] history and
  // [W, 3] phase-center shapes. Host readiness still comes from the image
  // event, never from snapshot_ready.
  Status publish_sar_td_snapshot(IModel& model,
                                 const BlockHeader& header,
                                 const SarTdSnapshot& view) noexcept {
    auto* value = dynamic_cast<SarReference*>(&model);
    if (!value || !value->sealed || !is_ok(value->fault) ||
        value->profile.input_law != SarReferenceInputLaw::td_sampled_zoh)
      return invalid("SAR TD snapshot reference is not live");
    const SarImageReferenceProfile& profile = value->profile;
    const radio::TimelineRows& timing = *profile.signal.timeline;
    if (header.run_id != profile.run_id || header.receiver_id != timing.receiver_id ||
        header.window_count < 1 || header.window_begin < timing.first_window ||
        header.window_begin - timing.first_window > timing.planned_windows ||
        header.window_count > timing.planned_windows - (header.window_begin - timing.first_window))
      return invalid("SAR TD snapshot collection identity differs");

    Status status = processing::shape(view.history,
                                      DType::c64,
                                      Device::host_pinned,
                                      {header.window_count, profile.td.frequency_count});
    if (is_ok(status))
      status = processing::shape(view.tx_phase_centers,
                                 DType::f64,
                                 Device::host_pinned,
                                 {header.window_count, 3});
    if (is_ok(status))
      status = processing::shape(view.rx_phase_centers,
                                 DType::f64,
                                 Device::host_pinned,
                                 {header.window_count, 3});
    if (!is_ok(status)) return status;

    value->snapshot = view;
    value->snapshot_header = header;
    value->snapshot_ready = true;
    return success();
  }

  // Recheck the source law and the snapshot shapes. No CUDA wait: the caller
  // must already be ordered after the image event.
  Status sar_td_snapshot(const IModel& model,
                         const BlockHeader& header,
                         SarTdSnapshot& out) noexcept {
    const auto* value = dynamic_cast<const SarReference*>(&model);
    if (!value || !value->sealed || !value->snapshot_ready || !is_ok(value->fault) ||
        value->profile.input_law != SarReferenceInputLaw::td_sampled_zoh ||
        !same_acquisition(value->snapshot_header, header))
      return invalid("SAR TD history snapshot is absent, stale or foreign");
    Status status = source_law(*value);
    if (is_ok(status))
      status = processing::shape(value->snapshot.history,
                                 DType::c64,
                                 Device::host_pinned,
                                 {header.window_count, value->profile.td.frequency_count});
    if (is_ok(status))
      status = processing::shape(value->snapshot.tx_phase_centers,
                                 DType::f64,
                                 Device::host_pinned,
                                 {header.window_count, 3});
    if (is_ok(status))
      status = processing::shape(value->snapshot.rx_phase_centers,
                                 DType::f64,
                                 Device::host_pinned,
                                 {header.window_count, 3});
    if (is_ok(status)) out = value->snapshot;
    return status;
  }

  // Checks the bound models and descriptors, not the origin of the sample bytes.
  Status validate_sar_reference(const IModel& model,
                                const PulseBlock& pulse,
                                const SignalBlock& signal) noexcept {
    const auto* value = dynamic_cast<const SarReference*>(&model);
    if (!value || !value->sealed) return invalid("SAR reference is not sealed");
    if (!is_ok(value->fault)) return value->fault;
    Status status = source_law(*value);
    SignalReferenceView view{};
    if (is_ok(status))
      status = scene::signal_reference_view(value->profile.signal, pulse, signal, view);
    if (is_ok(status) && (pulse.header.run_id != value->profile.run_id ||
                          signal.header.noise_power != value->profile.output_noise_power_w ||
                          signal.header.cal_constant != 1 || !std::isnan(signal.header.nesz_m2)))
      status = invalid("SAR input receiver quantity differs from prepared law");

    if (is_ok(status) && value->profile.input_law == SarReferenceInputLaw::td_sampled_zoh) {
      // A block that carries earlier transmissions (tx_count != window_count)
      // is only supported when no bound model declares a workspace.
      if (pulse.header.tx_count != pulse.header.window_count) {
        const IModel* models[] = {value->timeline, value->waveform};
        for (const IModel* bound_model : models)
          if (bound_model) {
            const WorkspaceRequirements needs =
                bound_model->workspace_requirements(pulse.header.window_count);
            if (needs.minimum_bytes || needs.preferred_bytes || needs.persistent_bytes)
              return unsupported("SAR TD history requires zero-workspace bound models");
          }
      }
    } else if (is_ok(status))
      status = fd_noise_support(*value, pulse);
    return status;
  }

  // The writer must bind the very same timeline as the imager (equal metadata
  // from another model is not enough) and read a signal of the same source law.
  Status match_sar_reference(const IModel& model,
                             const ITimeline& timeline,
                             const SignalDescription& signal) noexcept {
    const auto* value = dynamic_cast<const SarReference*>(&model);
    if (!value || !value->sealed) return invalid("SAR reference is not sealed");
    if (!is_ok(value->fault)) return value->fault;
    if (value->timeline != &timeline || signal.domain != value->signal.domain ||
        signal.fd_fourier_scale_s != value->signal.fd_fourier_scale_s ||
        signal.fd_noise_interval_s != value->signal.fd_noise_interval_s ||
        signal.noise_power != value->signal.noise_power)
      return invalid("SAR writer and image bindings or input signals differ");
    return source_law(*value);
  }

  // A failed query leaves out unchanged.
  Status copy_sar_reference(const IModel& model, SarImageReferenceProfile& out) noexcept {
    const auto* value = dynamic_cast<const SarReference*>(&model);
    if (!value) return unsupported("model is not the installed SAR reference");
    if (!is_ok(value->fault)) return value->fault;
    if (!value->sealed) return failure(StatusCode::work_limit, "SAR reference is not sealed");
    out = value->profile;
    return success();
  }

  // Register the FD and TD reference models.
  Status register_sar_reference_model(Registry& registry) noexcept {
    Status status = registry.add_model({kMetadata,
                                        &kSchema,
                                        {nullptr,
                                         [](void*, const Params& params, IModel*& out) noexcept {
                                           return create_model<SarReference>(out, params);
                                         },
                                         delete_model},
                                        {}});
    if (!is_ok(status)) return status;
    return registry.add_model({kTdMetadata,
                               &kTdSchema,
                               {nullptr,
                                [](void*, const Params& params, IModel*& out) noexcept {
                                  return create_model<SarReference>(out, params, true);
                                },
                                delete_model},
                               {}});
  }
}  // namespace curf::scene::detail

namespace curf::scene {
  Status sar_image_reference_profile(const IModel& model, SarImageReferenceProfile& out) noexcept {
    return detail::copy_sar_reference(model, out);
  }
}  // namespace curf::scene
