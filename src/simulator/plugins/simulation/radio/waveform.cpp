// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Configures pulsed waveforms and exposes their exact forms.
 *
 * One Waveform model covers LFM, Gaussian, rectangular, phase-coded,
 * stepped-FM and ideal-FD pulses. The constructor resolves the authored
 * family into a WaveformForm (support, energy, law) plus any chip or
 * frequency tables; prepare uploads those tables to the GPU, and a
 * collection start after a parameter replacement uploads them again.
 * Times are transmit-local seconds; energy_s is the power integral in seconds.
 */
#include <curf/simulation/radio/phase_codes.hpp>

#include "radio/radio_models.hpp"

namespace curf::scene::detail {
  namespace {
    // Coded and stepped pulses restart their phase every pulse.
    void require_reset_phase(const Params& params, const char* message) {
      if (const Params* policy = find(params, "phase_policy"))
        require(equal(text(*policy), "reset"), message);
    }

    // Read the code's chip duration and support origin and set the
    // duration/bandwidth/energy that follow from them. A unit-magnitude chip
    // gives energy N * chip duration.
    void read_chip_timing(const Params& params, Waveform& waveform) {
      WaveformForm& law = waveform.law;
      WaveformForm::PhaseCode& code = law.phase_code;
      code.chip_duration_s = number(get(params, "chip_duration"));
      law.sample_origin_s = number(get(params, "support_origin"));
      require(code.chip_duration_s > 0, "code chip duration must be positive");
      require_reset_phase(params, "code phase policy must be reset");

      waveform.description.duration_s = static_cast<double>(code.count) * code.chip_duration_s;
      waveform.description.bandwidth_hz = 1 / code.chip_duration_s;
      law.energy_s = waveform.description.duration_s;
    }

    // Store chip boundaries origin + j * chip duration. Each must be finite
    // and larger than the previous one; a tiny chip beside a large origin
    // could otherwise round two boundaries together.
    void build_chip_edges(Waveform& waveform) {
      std::vector<double>& edges = waveform.edge_storage;
      edges.resize(waveform.chip_storage.size() + 1);
      for (std::size_t j = 0; j < edges.size(); ++j) {
        const double edge = waveform.law.sample_origin_s +
                            static_cast<double>(j) * waveform.law.phase_code.chip_duration_s;
        require(std::isfinite(edge) && (j == 0 || edge > edges[j - 1]),
                "code chip boundaries must be finite and strictly increasing");
        edges[j] = edge;
      }
      waveform.law.support_end_s = edges.back();
    }

    // LFM over [0, T) with slope B / T. The signed bandwidth keeps the sweep
    // direction; the evaluator uses phase 0.5*(B/T)*t^2 - 0.5*B*t cycles.
    void read_lfm(const Params& params, Waveform& waveform) {
      WaveformInfo& info = waveform.description;
      WaveformForm& law = waveform.law;
      law.family = WaveformFamily::lfm;
      info.duration_s = number(get(params, "duration"));
      info.bandwidth_hz = number(get(params, "bandwidth"));
      require(info.duration_s > 0, "LFM duration must be positive");

      info.chirp_slope_hz_per_s = info.bandwidth_hz / info.duration_s;
      law.lfm = {info.duration_s, info.bandwidth_hz, info.chirp_slope_hz_per_s};
      law.sample_origin_s = 0;
      law.support_end_s = info.duration_s;
      law.energy_s = info.duration_s;
    }

    // Gaussian voltage exp(-0.5 (t/sigma)^2) truncated at +/- K sigma. Its
    // power integral is sqrt(pi) sigma erf(K); it is not normalized.
    void read_gaussian(const Params& params, Waveform& waveform) {
      WaveformForm& law = waveform.law;
      WaveformForm::Gaussian& gaussian = law.gaussian;
      law.family = WaveformFamily::gaussian;
      gaussian.sigma_s = number(get(params, "sigma"));
      gaussian.support_sigma = number(get(params, "support_sigma"));
      require(gaussian.sigma_s > 0 && gaussian.support_sigma > 0 && gaussian.support_sigma <= 8,
              "Gaussian support is unsupported");

      law.sample_origin_s = -gaussian.sigma_s * gaussian.support_sigma;
      law.support_end_s = -law.sample_origin_s;
      waveform.description.duration_s = 2 * law.support_end_s;
      law.energy_s = std::sqrt(kPi) * gaussian.sigma_s * std::erf(gaussian.support_sigma);
      waveform.description.bandwidth_hz = 1 / (2 * kPi * gaussian.sigma_s);
    }

    void read_rectangular(const Params& params, Waveform& waveform) {
      WaveformForm& law = waveform.law;
      law.family = WaveformFamily::rectangular;
      waveform.description.duration_s = number(get(params, "duration"));
      law.rectangular.duration_s = waveform.description.duration_s;
      law.sample_origin_s = number(get(params, "support_origin"));
      law.support_end_s = law.sample_origin_s + waveform.description.duration_s;
      law.energy_s = waveform.description.duration_s;
    }

    // An authored or replacement chip: within 1e-12 of unit magnitude (so
    // finite), then divided by its norm. `out` is written only on success.
    bool unit_chip(double real_part, double imag_part, c128& out) noexcept {
      const double norm = std::hypot(real_part, imag_part);
      if (!std::isfinite(norm) || std::abs(norm - 1) > 1e-12) return false;
      out = {real_part / norm, imag_part / norm};
      return true;
    }

    // Barker-13 signs, or authored [real, imag] chips. Authored chips must be
    // within 1e-12 of unit magnitude and are then divided by their norm.
    void read_authored_code(const Params& params, bool barker13, Waveform& waveform) {
      waveform.law.family = WaveformFamily::phase_code;
      std::vector<c128>& chips = waveform.chip_storage;
      if (barker13) {
        constexpr double signs[] = {1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1};
        waveform.law.phase_code.count = 13;
        chips.resize(13);
        for (std::int32_t j = 0; j < 13; ++j) chips[j] = {signs[j], 0};
      } else {
        const ParamList authored =
            list(get(params, "chips"), 1, std::numeric_limits<std::int32_t>::max());
        waveform.law.phase_code.count = static_cast<std::int32_t>(authored.size);
        chips.resize(authored.size);
        for (std::size_t j = 0; j < authored.size; ++j) {
          const ParamList pair = list(authored.data[j], 2, 2);
          require(unit_chip(number(pair.data[0]), number(pair.data[1]), chips[j]),
                  "phase-code chips must have unit magnitude");
        }
      }

      read_chip_timing(params, waveform);
      require(std::isfinite(waveform.description.bandwidth_hz), "code chip rate is nonfinite");
      build_chip_edges(waveform);
    }

    radio::PhaseCodeFamily polyphase_family(ParamString name) {
      if (equal(name, "frank")) return radio::PhaseCodeFamily::frank;
      if (equal(name, "p1")) return radio::PhaseCodeFamily::p1;
      if (equal(name, "p2")) return radio::PhaseCodeFamily::p2;
      if (equal(name, "p3")) return radio::PhaseCodeFamily::p3;
      if (equal(name, "p4")) return radio::PhaseCodeFamily::p4;
      require(equal(name, "zadoff_chu"), "polyphase code is unsupported");
      return radio::PhaseCodeFamily::zadoff_chu;
    }

    // Generate a named Barker or polyphase code with the shared radio helper.
    // Chips keep the helper's raw cos/sin values without renormalizing.
    // `maximum_setup_bytes` limits the host chip and edge storage
    // (N complex chips + N+1 edges); larger requests fail with work_limit.
    void read_named_code(const Params& params,
                         bool polyphase,
                         const Waveform* reuse,
                         Waveform& waveform) {
      WaveformForm& law = waveform.law;
      const WaveformInfo& info = waveform.description;
      law.family = WaveformFamily::phase_code;
      const std::int64_t chip_count = integer(get(params, "chip_count"));
      require(chip_count >= 1 && chip_count <= std::numeric_limits<std::int32_t>::max(),
              "named code chip count exceeds the int32 chip representation");
      law.phase_code.count = static_cast<std::int32_t>(chip_count);

      // Check the support before allocating anything large.
      read_chip_timing(params, waveform);
      law.support_end_s = law.sample_origin_s + info.duration_s;
      require(info.duration_s > 0 && std::isfinite(info.duration_s) &&
                  std::isfinite(info.bandwidth_hz) && info.bandwidth_hz > 0 &&
                  std::isfinite(law.support_end_s) && law.support_end_s > law.sample_origin_s,
              "named code support or chip rate is nonfinite or empty");

      radio::PhaseCodeFamily family = radio::PhaseCodeFamily::barker;
      std::int64_t sequence_index = 1;  // Only Zadoff-Chu uses it.
      if (polyphase) {
        family = polyphase_family(text(get(params, "code")));
        sequence_index = integer(params, "sequence_index", 1);
      }

      // Every size product must stay representable before allocation.
      const std::int64_t maximum_bytes =
          integer(params, "maximum_setup_bytes", std::numeric_limits<std::int64_t>::max());
      require(maximum_bytes >= 0, "named code setup byte budget must be nonnegative");
      require(std::in_range<std::size_t>(chip_count),
              "named code chip count exceeds the host size range");
      const auto chips = static_cast<std::size_t>(chip_count);
      require(chips < std::numeric_limits<std::size_t>::max(), "named code edge count overflows");
      const std::size_t edges = chips + 1;
      require(
          chips <= waveform.chip_storage.max_size() && edges <= waveform.edge_storage.max_size(),
          "named code count exceeds host vector storage");
      require(chips <= std::numeric_limits<std::size_t>::max() / sizeof(c128) &&
                  edges <= std::numeric_limits<std::size_t>::max() / sizeof(double),
              "named code storage byte product overflows");
      const std::size_t chip_bytes = chips * sizeof(c128);
      const std::size_t edge_bytes = edges * sizeof(double);
      require(chip_bytes <= std::numeric_limits<std::size_t>::max() - edge_bytes,
              "named code combined storage size overflows");
      const std::size_t setup_bytes = chip_bytes + edge_bytes;
      require(setup_bytes <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()),
              "named code upload size exceeds the tensor index range");
      if (setup_bytes > static_cast<std::uint64_t>(maximum_bytes))
        throw failure(StatusCode::work_limit, "named code storage exceeds the setup byte budget");

      // Equal generator inputs give equal chips: a candidate for a replacement copies the
      // chips of the model it would replace instead of generating them again.
      const Waveform::NamedCode key{
          true,
          static_cast<std::uint8_t>(family),
          chip_count,
          family == radio::PhaseCodeFamily::zadoff_chu ? sequence_index : 1};
      if (reuse && reuse->named == key) {
        waveform.chip_storage = reuse->overridden ? reuse->param_chips : reuse->chip_storage;
      } else {
        const Status status = radio::generate_phase_code_chips(family,
                                                               chip_count,
                                                               sequence_index,
                                                               chip_bytes,
                                                               waveform.chip_storage);
        if (!is_ok(status)) throw status;
      }
      waveform.named = key;

      // Echoes use these exact boundaries, not a rounded sample-grid index.
      build_chip_edges(waveform);
    }

    // Stepped FM: N steps, each a constant tone with its phase reset. The
    // shared radio helper rounds the step duration to whole samples (ties to
    // even) and checks Nyquist and boundary spacing. Duration and energy are
    // the realized N * samples_per_step / fs; bandwidth is N * frequency step.
    void read_stepped_fm(const Params& params, Waveform& waveform) {
      WaveformForm& law = waveform.law;
      law.family = WaveformFamily::stepped_fm;
      require_reset_phase(params, "stepped-FM phase policy must be reset");

      const std::int64_t maximum_bytes =
          integer(params, "maximum_setup_bytes", std::numeric_limits<std::int64_t>::max());
      require(maximum_bytes >= 0, "stepped-FM setup byte budget must be nonnegative");
      // Clamp a budget beyond the address space; the helper checks real sizes.
      const auto unsigned_maximum = static_cast<std::uint64_t>(maximum_bytes);
      const std::size_t budget = unsigned_maximum > std::numeric_limits<std::size_t>::max()
                                     ? std::numeric_limits<std::size_t>::max()
                                     : static_cast<std::size_t>(unsigned_maximum);

      radio::SteppedFmDefinition definition{};
      const Status status = radio::prepare_stepped_fm(number(get(params, "sample_rate_hz")),
                                                      integer(get(params, "num_steps")),
                                                      number(get(params, "step_duration_s")),
                                                      real(params, "start_frequency_hz", 0),
                                                      number(get(params, "frequency_step_hz")),
                                                      real(params, "frequency_offset_hz", 0),
                                                      budget,
                                                      definition,
                                                      waveform.step_frequencies_hz,
                                                      waveform.step_edges_s);
      if (!is_ok(status)) throw status;

      law.stepped_fm = {definition.num_steps,
                        definition.samples_per_step,
                        definition.total_samples,
                        definition.sample_rate_hz,
                        nullptr,
                        nullptr};
      law.sample_origin_s = 0;
      law.support_end_s = waveform.step_edges_s.back();
      waveform.description.duration_s = law.support_end_s;
      waveform.description.bandwidth_hz =
          static_cast<double>(definition.num_steps) * definition.frequency_step_hz;
      law.energy_s = waveform.description.duration_s;
    }

    // Ideal FD SAR pulse: a flat spectrum with the authored energy.
    void read_ideal_fd(const Params& params, Waveform& waveform) {
      WaveformForm& law = waveform.law;
      law.family = WaveformFamily::ideal_fd;
      waveform.description.duration_s = number(get(params, "pulse_energy"));
      law.energy_s = waveform.description.duration_s;
      law.support_end_s = waveform.description.duration_s;
    }

    // Copy two host arrays into one persistent device allocation, back to back,
    // and wait for the copies. `storage` is set only on success.
    Status upload_pair(const RunContext& run,
                       const void* first,
                       std::size_t first_bytes,
                       const void* second,
                       std::size_t second_bytes,
                       Tensor& storage) noexcept {
      Tensor allocation;
      const std::array<std::int64_t, 1> shape{
          static_cast<std::int64_t>(first_bytes + second_bytes)};
      Status status = prepare_tensor(run, DType::u8, Device::cuda, shape, allocation);
      if (!is_ok(status)) return status;

      Stream stream;
      status = prepare_stream(run, stream);
      auto* destination = static_cast<unsigned char*>(allocation.data());
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(destination,
                                             first,
                                             first_bytes,
                                             cudaMemcpyHostToDevice,
                                             stream.handle()));
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(destination + first_bytes,
                                             second,
                                             second_bytes,
                                             cudaMemcpyHostToDevice,
                                             stream.handle()));

      // Wait even after a failed copy, but report the first error.
      const Status completion = stream.valid() ? stream.synchronize() : success();
      if (is_ok(status)) status = completion;
      if (is_ok(status)) storage = std::move(allocation);
      return status;
    }
  }  // namespace

  Waveform::Waveform(const Params& params, const Waveform* reuse) {
    const ParamString family = text(get(params, "family"));
    description.kind = WaveformKind::pulsed;
    description.phase_policy = WaveformPhasePolicy::reset;

    if (equal(family, "lfm")) {
      variant = Variant::lfm;
      read_lfm(params, *this);
    } else if (equal(family, "gaussian")) {
      variant = Variant::gaussian;
      read_gaussian(params, *this);
    } else if (equal(family, "rectangular")) {
      variant = Variant::rectangular;
      read_rectangular(params, *this);
    } else if (equal(family, "barker13") || equal(family, "phase_code")) {
      variant = equal(family, "barker13") ? Variant::barker13 : Variant::phase_code;
      read_authored_code(params, variant == Variant::barker13, *this);
    } else if (equal(family, "barker") || equal(family, "polyphase")) {
      variant = equal(family, "polyphase") ? Variant::polyphase : Variant::barker;
      read_named_code(params, variant == Variant::polyphase, reuse, *this);
    } else if (equal(family, "stepped_fm")) {
      variant = Variant::stepped_fm;
      read_stepped_fm(params, *this);
    } else {
      require(equal(family, "ideal_fd"), "waveform family is unsupported");
      variant = Variant::ideal_fd;
      read_ideal_fd(params, *this);
    }

    require(law.energy_s > 0 && std::isfinite(law.energy_s) && std::isfinite(law.support_end_s) &&
                std::isfinite(description.chirp_slope_hz_per_s),
            "waveform profile is nonfinite or empty");
    law.bandwidth_hz = description.bandwidth_hz;

    // A phase code's device table holds chip_capacity chips (absent: the code's count), so
    // that a replacement of up to that many chips is written in place.
    if (law.family == WaveformFamily::phase_code) {
      authored_capacity = integer(params, "chip_capacity", 0);
      chip_capacity = authored_capacity != 0 ? authored_capacity : law.phase_code.count;
      require(chip_capacity >= law.phase_code.count &&
                  chip_capacity <= std::numeric_limits<std::int32_t>::max(),
              "waveform chip_capacity must hold the code's chips and fit int32");
    }
  }

  ModelInfo Waveform::info() const noexcept {
    return model_info("curf.simulation.waveform.pulsed", "IWaveform");
  }

  // Upload the stepped-FM frequency/edge table or the chip/edge table, into
  // storage sized for the configured steps or chip_capacity chips; a
  // collection start after a replacement rewrites it (apply_collection_start).
  // Other envelopes have nothing to upload.
  Status Waveform::prepare(const RunContext& run) noexcept {
    if (law.family == WaveformFamily::stepped_fm) {
      if (prepared) return invalid("stepped-FM waveform is already prepared");
      Status status = check_run_context(run);
      if (!is_ok(status)) return status;

      // Layout: f64 frequencies[N] then f64 edges[N+1].
      const std::size_t frequency_bytes = step_frequencies_hz.size() * sizeof(double);
      Tensor storage;
      status = upload_pair(run,
                           step_frequencies_hz.data(),
                           frequency_bytes,
                           step_edges_s.data(),
                           step_edges_s.size() * sizeof(double),
                           storage);
      if (!is_ok(status)) return status;

      // The collection start rewrites the table in place on this stream.
      status = prepare_stream(run, upload_stream);
      if (!is_ok(status)) return status;
      step_storage = std::move(storage);
      point_law();
      prepared = true;
      return success();
    }

    if (law.family != WaveformFamily::phase_code) return prepare_once(prepared, run);
    if (prepared) return invalid("coded waveform is already prepared");
    Status status = check_run_context(run);
    if (!is_ok(status)) return status;

    // Layout: c128 chips[C] then f64 edges[C+1] for C = chip_capacity; the
    // c128 size keeps the edges aligned for double access. The first count
    // chips and count + 1 edges are the code; the rest is reserved for a
    // longer replacement. The executor's setup pool charges it to the device
    // budget, and the memory plan counts it as this model's resident storage.
    const auto capacity = static_cast<std::size_t>(chip_capacity);
    const std::array<std::int64_t, 1> shape{
        static_cast<std::int64_t>(capacity * sizeof(c128) + (capacity + 1) * sizeof(double))};
    Tensor storage;
    status = prepare_tensor(run, DType::u8, Device::cuda, shape, storage);
    // replace_chips and the collection start rewrite the tables in place on this stream.
    if (is_ok(status)) status = prepare_stream(run, upload_stream);
    if (!is_ok(status)) return status;
    try {
      param_chips.reserve(chip_storage.size());
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "coded waveform host allocation failed");
    }
    code_storage = std::move(storage);
    point_law();
    status = upload_tables();
    if (!is_ok(status)) return status;
    prepared = true;
    return success();
  }

  // Any phase code (barker13, barker, polyphase or phase_code) of the
  // configured count. A replacement chip follows the authored phase_code rule,
  // so a named code replaced by its own chips may differ by its normalization.
  Status Waveform::check_chips(std::uint32_t id, std::span<const c128> chips) const noexcept {
    if (id) return invalid("pulsed waveform has only ID zero");
    if (law.family != WaveformFamily::phase_code)
      return unsupported("chip replacement needs a phase-coded waveform");
    if (!prepared) return invalid("chip replacement needs a prepared waveform");
    if (chips.size() != chip_storage.size())
      return invalid("replacement chips differ from the configured chip count");
    for (const c128& chip : chips) {
      c128 unit{};
      if (!std::isfinite(chip.real()) || !std::isfinite(chip.imag()))
        return invalid("replacement chips must be finite");
      if (!unit_chip(chip.real(), chip.imag(), unit))
        return invalid("phase-code chips must have unit magnitude");
    }
    return success();
  }

  // Overwrite the chip half of the device table in place (the edges and the
  // pointers stay) and wait, so later work on any stream reads the new chips.
  // The caller guarantees no earlier work still reads the table. The chips of
  // the parameters are kept (in storage reserved for them), so that a later
  // replacement can tell what its parameters describe.
  Status Waveform::replace_chips(std::uint32_t id, std::span<const c128> chips) noexcept {
    Status status = check_chips(id, chips);
    if (!is_ok(status)) return status;
    if (!overridden) {
      if (param_chips.capacity() < chip_storage.size())
        return failure(StatusCode::internal, "coded waveform chip storage was not reserved");
      param_chips.assign(chip_storage.begin(), chip_storage.end());
      overridden = true;
    }
    // The host chips can differ from the device table only after a failed
    // copy, which the Session latches as the run fault.
    for (std::size_t j = 0; j < chips.size(); ++j)
      unit_chip(chips[j].real(), chips[j].imag(), chip_storage[j]);
    status = cuda_status(cudaMemcpyAsync(code_storage.data(),
                                         chip_storage.data(),
                                         chip_storage.size() * sizeof(c128),
                                         cudaMemcpyHostToDevice,
                                         upload_stream.handle()));
    const Status completion = upload_stream.synchronize();
    return is_ok(status) ? completion : status;
  }

  // The collection has a single waveform, ID zero.
  WaveformInfo Waveform::describe(std::uint32_t id) const noexcept {
    return id == 0 ? description : WaveformInfo{};
  }

  Status Waveform::form(std::uint32_t id, WaveformForm& out) const noexcept {
    if (id) return invalid("pulsed waveform has only ID zero");
    out = law;
    return success();
  }

  Status check_form(const WaveformForm& form, bool device) noexcept {
    if (form.family > WaveformFamily::fmcw || !std::isfinite(form.sample_origin_s) ||
        !std::isfinite(form.support_end_s) || !(form.support_end_s >= form.sample_origin_s) ||
        !std::isfinite(form.energy_s) || !(form.energy_s > 0))
      return invalid("waveform form header is invalid");
    switch (form.family) {
      case WaveformFamily::lfm:
        if (!std::isfinite(form.lfm.slope_hz_per_s) || !std::isfinite(form.lfm.bandwidth_hz))
          return invalid("LFM form is nonfinite");
        break;
      case WaveformFamily::gaussian:
        if (!(form.gaussian.sigma_s > 0) || !std::isfinite(form.gaussian.sigma_s))
          return invalid("Gaussian form width is invalid");
        break;
      case WaveformFamily::phase_code:
        if (form.phase_code.count < 1 || !(form.phase_code.chip_duration_s > 0) ||
            (device && (!form.phase_code.chips || !form.phase_code.edges_s)))
          return invalid("phase-code form tables are invalid");
        break;
      case WaveformFamily::stepped_fm:
        if (form.stepped_fm.step_count < 1 || form.stepped_fm.samples_per_step < 1 ||
            form.stepped_fm.samples_per_step > INT64_MAX / form.stepped_fm.step_count ||
            form.stepped_fm.total_samples !=
                form.stepped_fm.step_count * form.stepped_fm.samples_per_step ||
            !(form.stepped_fm.sample_rate_hz > 0) ||
            (device && (!form.stepped_fm.frequencies_hz || !form.stepped_fm.edges_s)))
          return invalid("stepped-FM form tables are invalid");
        break;
      case WaveformFamily::sampled:
        if (form.sampled.count < 1 || !(form.sampled.rate_hz > 0) ||
            !std::isfinite(form.sampled.rate_hz) || !std::isfinite(form.sampled.origin_s) ||
            (device && !form.sampled.samples))
          return invalid("sampled form table is invalid");
        break;
      case WaveformFamily::fmcw:
        if (form.sample_origin_s != 0 || !(form.support_end_s > 0) ||
            !std::isfinite(form.fmcw.initial_frequency_hz) ||
            !std::isfinite(form.fmcw.slope_hz_per_s) || !std::isfinite(form.fmcw.anchor_fraction) ||
            !std::isfinite(form.fmcw.bridge_start_s) ||
            !std::isfinite(form.fmcw.bridge_slope_hz_per_s))
          return invalid("FMCW form law is invalid");
        break;
      default:
        break;
    }
    return success();
  }

  Status waveform_form(const IWaveform& waveform, bool device, WaveformForm& out) noexcept {
    WaveformForm value{};
    Status status = waveform.form(0, value);
    if (is_ok(status)) status = check_form(value, device);
    if (is_ok(status)) out = value;
    return status;
  }
}  // namespace curf::scene::detail
