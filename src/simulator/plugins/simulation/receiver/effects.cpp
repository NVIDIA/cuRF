// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Configures the built-in receiver effects and describes their output.
 *
 * Constructors read and check the authored params and round the f32
 * coefficients. describe() transforms the composition-time signal
 * description: noise power, circularity, IQ balance, DC and the gate and
 * blank intervals. The kernels and apply() live in effect_kernels.cu.
 */
#include "receiver/effects.hpp"

namespace curf::scene::detail {
  namespace {
    // Copy a 1..63 byte identifier into zeroed storage.
    void effect_string(const Params& value, char (&out)[64]) {
      const ParamString identifier = text(value);
      require(
          (identifier.data != nullptr) && (identifier.size != 0u) && identifier.size < sizeof(out),
          "receiver identifier needs 1..63 bytes");
      for (std::size_t i = 0; i < identifier.size; ++i)
        require(identifier.data[i] != 0, "receiver identifier contains NUL");
      std::memcpy(out, identifier.data, identifier.size);
    }

    // Read a nonempty half-open [begin, end] interval in seconds.
    TimeInterval read_interval(const Params& value) {
      const ParamList pair = list(value, 2, 2);
      const TimeInterval interval{number(pair.data[0]), number(pair.data[1])};
      require(interval.begin_s < interval.end_s, "receiver interval must be nonempty");
      return interval;
    }

    void require_round_to_nearest() {
      require(std::fegetround() == FE_TONEAREST, "receiver setup requires round-to-nearest");
    }
  }  // namespace

  float effect_float(double value) {
    require(std::isfinite(value) && std::abs(value) <= std::numeric_limits<float>::max(),
            "receiver coefficient is nonfinite or exceeds f32 range");
    const auto rounded = static_cast<float>(value);
    require(
        std::isfinite(rounded) &&
            (value == 0 || (std::abs(rounded) >= std::numeric_limits<float>::min() &&
                            std::abs((static_cast<double>(rounded) - value) / value) <= 0x1p-23)),
        "receiver coefficient overflows, underflows or exceeds f32 rounding bound");
    return rounded;
  }

  // ---------------------------------------------------------------------------
  // Gate
  // ---------------------------------------------------------------------------

  ReceiveGate::ReceiveGate(const Params& params) {
    require_round_to_nearest();
    gate_ = read_interval(get(params, "receive_gate_s"));
  }

  ModelInfo ReceiveGate::info() const noexcept {
    return model_info("curf.simulation.receiver.gate", "IReceiverEffect");
  }

  // The gate acts on the incident signal, so nothing may be added before it.
  Status ReceiveGate::describe(const SignalDescription& in, SignalDescription& out) const noexcept {
    const Status status = check_description(in, domains());
    if (!is_ok(status)) return status;
    if (in.noise_power != 0 || !in.dc_free || in.gate_enabled || in.blank_count)
      return invalid("receive gate must come before noise, DC, blanking and other gates");
    out = in;
    out.gate_enabled = true;
    out.gate_s = gate_;
    return success();
  }

  // ---------------------------------------------------------------------------
  // Thermal noise and system loss
  // ---------------------------------------------------------------------------

  ThermalNoise::ThermalNoise(const Params& params) {
    require_round_to_nearest();
    system_loss_ = real(params, "system_loss", 1);
    require(system_loss_ >= 1, "receiver system loss must be at least one");
    loss_scale_ = effect_float(1 / std::sqrt(system_loss_));

    const Params& noise = get(params, "noise");
    const ParamString mode = text(get(noise, "mode"));
    if (equal(mode, "hardware")) {
      mode_ = Mode::hardware;
      temperature_k_ = real(noise, "temperature_k", 290);
      noise_factor_ = real(noise, "noise_factor", 1);
      require(temperature_k_ >= 0 && noise_factor_ >= 1,
              "invalid receiver hardware noise controls");
      if (const Params* bandwidth = find(noise, "noise_bandwidth_hz")) {
        bandwidth_hz_ = number(*bandwidth);
        require(bandwidth_hz_ > 0, "receiver noise bandwidth must be positive");
      }
    } else if (equal(mode, "rms")) {
      mode_ = Mode::rms;
      rms_sqrt_w_ = number(get(noise, "complex_rms_sqrt_w"));
      require(rms_sqrt_w_ >= 0, "receiver complex RMS must be nonnegative");
    } else
      require(equal(mode, "off"), "unknown receiver noise mode");
  }

  ModelInfo ThermalNoise::info() const noexcept {
    return model_info("curf.simulation.receiver.thermal_noise", "IReceiverEffect");
  }

  // Hardware noise is N0 B with N0 = k T F: B is the authored bandwidth in
  // the time domains (by default the stream's sample rate) and the stream's
  // noise bandwidth (K / energy) in FD. The samples sit after the system
  // loss, so L scales the signal only and the SNR falls by L. Referred to the
  // antenna port instead, the noise would be k T F L against the unattenuated
  // signal: the same SNR. `bandwidth` is the B used (hardware mode only).
  Status ThermalNoise::variance(const SignalDescription& in,
                                double& out,
                                double& bandwidth) const noexcept {
    double value = 0;
    bool enabled = false;
    if (mode_ == Mode::hardware) {
      const bool fd = in.domain == Domain::fd_stepped;
      if (fd && bandwidth_hz_ != 0)
        return invalid("FD hardware noise takes its bandwidth from the signal");
      bandwidth = fd                  ? in.noise_bandwidth_hz
                  : bandwidth_hz_ > 0 ? bandwidth_hz_
                                      : in.sample_rate_hz;
      if (bandwidth <= 0 || !std::isfinite(bandwidth))
        return invalid(fd ? "FD hardware noise needs the signal's noise bandwidth"
                          : "time-domain hardware noise needs noise_bandwidth_hz or the "
                            "signal's sample rate");
      enabled = temperature_k_ > 0;
      if (enabled) {
        const double density = (kBoltzmann * temperature_k_) * noise_factor_;
        if (!std::isfinite(density) || density <= 0)
          return invalid("receiver hardware density overflows or underflows");
        value = density * bandwidth;
      }
    } else if (mode_ == Mode::rms) {
      enabled = rms_sqrt_w_ > 0;
      value = rms_sqrt_w_ * rms_sqrt_w_;
    }
    if (!std::isfinite(value) || value < 0 || (enabled && value == 0))
      return invalid("receiver requested variance overflows or underflows");
    out = value;
    return success();
  }

  // The f32 noise coefficient is sqrt(variance / 2); the added power 2 n^2 is
  // derived from the rounded coefficient. Earlier noise is scaled by the loss.
  Status ThermalNoise::describe(const SignalDescription& in,
                                SignalDescription& out) const noexcept {
    if (std::fegetround() != FE_TONEAREST)
      return invalid("receiver coefficients require round-to-nearest");
    Status status = check_description(in, domains());
    if (!is_ok(status)) return status;
    if (in.blank_count) return invalid("thermal noise must come before blanking");
    double requested = 0, bandwidth = 0;
    status = variance(in, requested, bandwidth);
    if (!is_ok(status)) return status;

    const double scale = std::sqrt(requested / 2);
    if (!std::isfinite(scale) || scale > std::numeric_limits<float>::max())
      return invalid("receiver noise coefficient exceeds f32 range");
    const auto noise = static_cast<float>(scale);
    if (requested > 0 && (noise == 0 || !(std::abs(noise) >= std::numeric_limits<float>::min()) ||
                          std::abs((static_cast<double>(noise) - scale) / scale) > 0x1p-23))
      return invalid("receiver noise coefficient exceeds normal f32 range");
    if (described_ && (domain_ != in.domain || noise_scale_ != noise))
      return invalid("thermal noise is applied to two streams with different statistics");

    const auto loss = static_cast<double>(loss_scale_), value = static_cast<double>(noise);
    SignalDescription result = in;
    result.noise_power = in.noise_power * (loss * loss) + 2 * (value * value);
    // The time domains record the bandwidth the noise was drawn for: B in
    // hardware mode, the sample rate for RMS noise (white per sample).
    if (in.domain != Domain::fd_stepped && mode_ != Mode::off)
      result.noise_bandwidth_hz = mode_ == Mode::hardware ? bandwidth : in.sample_rate_hz;
    status = check_noise_power(result.noise_power);
    if (!is_ok(status)) return status;
    out = result;
    described_ = true;
    domain_ = in.domain;
    noise_scale_ = noise;
    return success();
  }

  // ---------------------------------------------------------------------------
  // Residual phase
  // ---------------------------------------------------------------------------

  // The TX IDs are the transmission_ids list or, in polynomial mode, the
  // consecutive IDs first_transmission_id .. + transmission_count - 1.
  PhaseError::PhaseError(const Params& params) {
    require_round_to_nearest();
    const ParamString mode = text(get(params, "mode"));
    const bool polynomial = equal(mode, "polynomial");
    if (!polynomial) require(equal(mode, "table"), "unknown receiver phase mode");

    const Params* listed = find(params, "transmission_ids");
    const Params* first = polynomial ? find(params, "first_transmission_id") : nullptr;
    const Params* generated_count = polynomial ? find(params, "transmission_count") : nullptr;
    require((first == nullptr) == (generated_count == nullptr),
            "receiver first_transmission_id and transmission_count go together");
    require((listed == nullptr) != (first == nullptr),
            "receiver phase takes exactly one of transmission_ids and first_transmission_id");
    if (listed) {
      const ParamList ids = list(*listed, 1, std::numeric_limits<std::int32_t>::max());
      ids_.resize(ids.size);
      for (std::size_t i = 0; i < ids.size; ++i) {
        ids_[i] = integer(ids.data[i]);
        require(ids_[i] >= 0, "receiver TX ID must be nonnegative");
      }
      require_distinct(ids_, "receiver TX IDs must be distinct");
    } else {
      const std::int64_t id = integer(*first), count = integer(*generated_count);
      require(id >= 0, "receiver TX ID must be nonnegative");
      require(count >= 1 && count <= std::numeric_limits<std::int32_t>::max(),
              "receiver transmission_count must be a positive signed 32-bit count");
      require_id_range(id, count);
      ids_.resize(static_cast<std::size_t>(count));
      for (std::size_t i = 0; i < ids_.size(); ++i) ids_[i] = id + static_cast<std::int64_t>(i);
    }
    const std::size_t count = ids_.size();
    std::vector<double> phases(count, 0);

    if (polynomial) {
      // phase = quadratic u^2 + cubic u^3 with u running over [-1, 1] across
      // the complete collection, not across each block.
      const double quadratic_rad = real(params, "quadratic_rad", 0),
                   cubic_rad = real(params, "cubic_rad", 0);
      if (count > 1) {
        const double step = 2.0 / static_cast<double>(count - 1);
        for (std::size_t i = 0; i < count; ++i) {
          const double u = i + 1 == count ? 1.0 : static_cast<double>(i) * step + (-1.0);
          const double u2 = u * u, u3 = u2 * u;
          phases[i] = (quadratic_rad * u2) + (cubic_rad * u3);
        }
      }
    } else {
      const ParamList values = list(get(params, "phase_rad"), count, count);
      char source[64]{};
      effect_string(get(params, "source_id"), source);
      for (std::size_t i = 0; i < count; ++i) phases[i] = number(values.data[i]);
    }

    phasors_.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
      require(std::isfinite(phases[i]), "receiver phase overflows");
      phasors_[i] = phases[i] == 0
                        ? c64{1, 0}
                        : c64{effect_float(std::cos(phases[i])), effect_float(std::sin(phases[i]))};
    }
  }

  ModelInfo PhaseError::info() const noexcept {
    return model_info("curf.simulation.receiver.phase_error", "IReceiverEffect");
  }

  // A rotation keeps the noise power, circularity and balance. Zero IDs are
  // dechirped ramp indices only.
  Status PhaseError::describe(const SignalDescription& in, SignalDescription& out) const noexcept {
    const Status status = check_description(in, domains());
    if (!is_ok(status)) return status;
    if (in.domain != Domain::dechirped)
      for (const std::int64_t id : ids_)
        if (id < 1) return invalid("receiver TX ID must be positive outside dechirped FMCW");
    out = in;
    return success();
  }

  // The configured IDs are distinct, so the moved ones are too.
  Status PhaseError::check_collection_start(const CollectionStart& start) const noexcept {
    const std::int64_t shift = start.transmission_id_shift;
    if (shift == kUnknownTransmissionIdShift)
      return unsupported(
          "receiver phase error follows the transmission IDs, which this timeline's collection "
          "start does not report (CollectionStart::transmission_id_shift)");
    const std::int64_t lowest = start.timeline.domain == Domain::dechirped ? 0 : 1;
    for (const std::int64_t id : ids_)
      if ((shift > 0 && id > std::numeric_limits<std::int64_t>::max() - shift) ||
          id + shift < lowest)
        return invalid("receiver phase error IDs leave the transmission-ID range");
    return success();
  }

  // Lookups in apply() read the shift; nothing on the device changes.
  Status PhaseError::apply_collection_start(const CollectionStart& start) noexcept {
    const Status status = check_collection_start(start);
    if (is_ok(status)) shift_ = start.transmission_id_shift;
    return status;
  }

  // ---------------------------------------------------------------------------
  // Gain, IQ imbalance, DC and correction
  // ---------------------------------------------------------------------------

  GainError::GainError(const Params& params) {
    require_round_to_nearest();
    const double gain = number(get(params, "gain"));
    require(gain > 0, "receiver gain must be positive");
    gain_ = effect_float(gain);
  }

  ModelInfo GainError::info() const noexcept {
    return model_info("curf.simulation.receiver.gain", "IReceiverEffect");
  }

  Status GainError::check_params(const Params& params) const noexcept {
    return guarded_setup([&] {
      const GainError candidate(params);
      static_cast<void>(candidate);
    });
  }

  // The kernel takes the coefficient by value at each call.
  Status GainError::replace_params(const Params& params) noexcept {
    return guarded_setup([&] {
      const GainError candidate(params);
      gain_ = candidate.gain_;
    });
  }

  Status GainError::describe(const SignalDescription& in, SignalDescription& out) const noexcept {
    Status status = check_description(in, domains());
    if (!is_ok(status)) return status;
    const auto gain = static_cast<double>(gain_);
    SignalDescription result = in;
    result.noise_power = in.noise_power * (gain * gain);
    status = check_noise_power(result.noise_power);
    if (is_ok(status)) out = result;
    return status;
  }

  IqImbalance::IqImbalance(const Params& params) {
    require_round_to_nearest();
    const double gain_i = real(params, "gain_i", 1), gain_q = real(params, "gain_q", 1),
                 epsilon = real(params, "quadrature_error_rad", 0);
    require(gain_i > 0 && gain_q > 0, "IQ gains must be positive");
    m00_ = effect_float(gain_i);
    m10_ = effect_float(gain_q * std::sin(epsilon));
    m11_ = effect_float(gain_q * std::cos(epsilon));
  }

  ModelInfo IqImbalance::info() const noexcept {
    return model_info("curf.simulation.receiver.iq_imbalance", "IReceiverEffect");
  }

  // With circular input noise of quadrature variance s = P/2, I' has variance
  // m00^2 s and Q' (m10^2 + m11^2) s. The output stays circular only for
  // m10 = 0 and |m11| = |m00|, and complex-linear only for m11 = m00.
  Status IqImbalance::describe(const SignalDescription& in, SignalDescription& out) const noexcept {
    Status status = check_description(in, domains());
    if (!is_ok(status)) return status;
    if (!in.complex_linear) return invalid("IQ imbalance is applied once");
    if (in.noise_power > 0 && !in.proper_noise)
      return invalid("IQ imbalance needs circular input noise");
    const double m00 = static_cast<double>(m00_), m10 = static_cast<double>(m10_),
                 m11 = static_cast<double>(m11_), half = in.noise_power / 2;
    SignalDescription result = in;
    result.noise_power = (m00 * m00) * half + (m10 * m10 + m11 * m11) * half;
    result.proper_noise = in.noise_power == 0 || (m10_ == 0 && std::abs(m11_) == std::abs(m00_));
    result.complex_linear = m10_ == 0 && m11_ == m00_;
    status = check_noise_power(result.noise_power);
    if (is_ok(status)) out = result;
    return status;
  }

  DcOffset::DcOffset(const Params& params) {
    require_round_to_nearest();
    const ParamList values = list(get(params, "dc_sqrt_w"), 2, 2);
    dc_i_ = effect_float(number(values.data[0]));
    dc_q_ = effect_float(number(values.data[1]));
  }

  ModelInfo DcOffset::info() const noexcept {
    return model_info("curf.simulation.receiver.dc_offset", "IReceiverEffect");
  }

  Status DcOffset::describe(const SignalDescription& in, SignalDescription& out) const noexcept {
    const Status status = check_description(in, domains());
    if (!is_ok(status)) return status;
    if (in.blank_count) return invalid("DC offset must come before blanking");
    out = in;
    out.dc_free = in.dc_free && dc_i_ == 0 && dc_q_ == 0;
    return success();
  }

  Correction::Correction(const Params& params) {
    require_round_to_nearest();
    const ParamList values = list(get(params, "coefficient"), 2, 2);
    const double re = number(values.data[0]), im = number(values.data[1]);
    require(re != 0 || im != 0, "receiver correction is zero");
    char id[64]{};
    effect_string(get(params, "id"), id);
    c_re_ = effect_float(re);
    c_im_ = effect_float(im);
  }

  ModelInfo Correction::info() const noexcept {
    return model_info("curf.simulation.receiver.correction", "IReceiverEffect");
  }

  // |c z|^2 = |c|^2 |z|^2, whatever the noise circularity.
  Status Correction::describe(const SignalDescription& in, SignalDescription& out) const noexcept {
    Status status = check_description(in, domains());
    if (!is_ok(status)) return status;
    const auto re = static_cast<double>(c_re_), im = static_cast<double>(c_im_);
    SignalDescription result = in;
    result.noise_power = in.noise_power * (re * re + im * im);
    status = check_noise_power(result.noise_power);
    if (is_ok(status)) out = result;
    return status;
  }

  // ---------------------------------------------------------------------------
  // Blanking
  // ---------------------------------------------------------------------------

  // maximum_setup_bytes bounds the interval bytes, checked before anything is
  // allocated. Intervals must be sorted and disjoint; touching is allowed.
  ReceiveBlank::ReceiveBlank(const Params& params) {
    require_round_to_nearest();
    const std::int64_t budget = integer(params, "maximum_setup_bytes", INT64_MAX);
    require(budget >= 0, "receiver setup payload budget is negative");
    const ParamList entries = list(get(params, "blank_intervals_s"), 1, intervals_.max_size());
    require(entries.size <= static_cast<std::size_t>(INT64_MAX) / sizeof(TimeInterval),
            "receiver blank payload exceeds persistent-byte representation");
    require(entries.size * sizeof(TimeInterval) <= static_cast<std::uint64_t>(budget),
            "receiver blank intervals exceed setup payload budget");

    // Check the whole list before copying any of it.
    double previous_end = 0;
    for (std::size_t i = 0; i < entries.size; ++i) {
      const TimeInterval interval = read_interval(entries.data[i]);
      require((i == 0u) || previous_end <= interval.begin_s,
              "receiver blank intervals must be sorted and disjoint");
      previous_end = interval.end_s;
    }
    intervals_.reserve(entries.size);
    for (std::size_t i = 0; i < entries.size; ++i)
      intervals_.push_back(read_interval(entries.data[i]));
  }

  ModelInfo ReceiveBlank::info() const noexcept {
    return model_info("curf.simulation.receiver.blank", "IReceiverEffect");
  }

  // The described noise power stays the unblanked-sample power.
  Status ReceiveBlank::describe(const SignalDescription& in,
                                SignalDescription& out) const noexcept {
    const Status status = check_description(in, domains());
    if (!is_ok(status)) return status;
    if (in.blank_count) return invalid("a signal is blanked once");
    out = in;
    out.blanks_s = intervals_.data();
    out.blank_count = intervals_.size();
    return success();
  }

  // Upload the intervals to the runtime-planned persistent bytes.
  Status ReceiveBlank::prepare_storage(const RunContext& run, cudaStream_t stream) noexcept {
    TensorView storage{};
    Status status = prepare_model_persistent(run, *this, storage);
    if (!is_ok(status)) return status;
    const std::size_t bytes = intervals_.size() * sizeof(TimeInterval);
    if (storage.dtype != DType::u8 || storage.device != Device::cuda ||
        storage.device_id != run.device || storage.rank != 1 ||
        storage.shape[0] != static_cast<std::int64_t>(bytes) ||
        reinterpret_cast<std::uintptr_t>(storage.data) % alignof(TimeInterval))
      return invalid("receiver persistent blank storage differs");
    status = validate_dense_view(storage);
    if (is_ok(status))
      status = cuda_status(
          cudaMemcpyAsync(storage.data, intervals_.data(), bytes, cudaMemcpyHostToDevice, stream));
    if (is_ok(status)) device_intervals_ = storage;
    return status;
  }
}  // namespace curf::scene::detail
