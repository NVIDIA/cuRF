// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Range checks and owned copies of the Simulator's typed parts (the mode and domain
 * included) and the rules between parts. The dwell timing, identity and coverage rules are in
 * dwell.cpp.
 *
 * The ranges are those of the registered model schemas (the composer would refuse the same
 * values); a refusal names the field in the caller's terms, such as "timing.prf_hz".
 */
#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <curf/coordinates/array.hpp>
#include <curf/simulator/runtime/planning.hpp>
#include <limits>
#include <memory>
#include <new>
#include <numbers>
#include <span>
#include <string>
#include <unordered_set>

#include "internal.hpp"
#include "radio/ddm_code.hpp"
#include "radio/knot_hermite.hpp"
#include "radio/knot_rules.hpp"
#include "radio/rigid_motion.hpp"
#include "radio/triangle_grid.hpp"

namespace curf::simulator_detail {
  namespace {
    constexpr std::int64_t kInt32Max = std::numeric_limits<std::int32_t>::max();
    constexpr std::int64_t kInt64Max = std::numeric_limits<std::int64_t>::max();

    // Where a checked value is, in the caller's terms: a text, or `base[index]`. The text is
    // built only when a check fails (str), so checking a valid element allocates nothing. A
    // Path borrows its text: it is made and used within one full expression, or from a string
    // that outlives it.
    class Path {
     public:
      // NOLINTBEGIN(google-explicit-constructor,hicpp-explicit-conversions)
      Path(const std::string& text) noexcept : text_(text.c_str()) {}
      Path(const char* text) noexcept : text_(text) {}
      // NOLINTEND(google-explicit-constructor,hicpp-explicit-conversions)
      Path(const std::string& base, std::size_t index) noexcept
          : text_(base.c_str()), index_(index), indexed_(true) {}

      [[nodiscard]] std::string str() const {
        std::string result(text_);
        if (indexed_) result.append("[").append(std::to_string(index_)).append("]");
        return result;
      }

     private:
      const char* text_;
      std::size_t index_ = 0;
      bool indexed_ = false;
    };

    // The first refusal of one check, with its path and message in `error`.
    class Checker {
     public:
      explicit Checker(config::Error& error) noexcept : error_(error) {}

      [[nodiscard]] bool ok() const noexcept { return ok_; }
      [[nodiscard]] Status status() const noexcept { return ok_ ? success() : status_; }

      bool fail(const Path& path,
                const char* message,
                StatusCode code = StatusCode::invalid_argument) noexcept {
        if (!ok_) return false;
        ok_ = false;
        status_ = code == StatusCode::not_supported
                      ? unsupported("the Simulator does not support this request")
                      : failure(code, "a Simulator input is outside its range");
        std::snprintf(error_.path, sizeof(error_.path), "%s", path.str().c_str());
        std::snprintf(error_.message, sizeof(error_.message), "%s", message);
        return false;
      }
      bool require(bool condition, const Path& path, const char* message) noexcept {
        return condition || fail(path, message);
      }

      bool finite(double value, const Path& path) noexcept {
        return require(std::isfinite(value), path, "must be finite");
      }
      bool positive(double value, const Path& path) noexcept {
        return require(std::isfinite(value) && value > 0, path, "must be finite and above 0");
      }
      bool at_least(double value, double minimum, const Path& path, const char* message) {
        return require(std::isfinite(value) && value >= minimum, path, message);
      }
      // Positive and representable as a normal float.
      bool normal_float(double value, const Path& path) noexcept {
        return require(std::isfinite(value) && value >= FLT_MIN && value <= FLT_MAX,
                       path,
                       "must be above 0 and a normal single-precision value");
      }
      bool finite_float(double value, const Path& path) noexcept {
        return require(std::isfinite(value) && std::abs(value) <= FLT_MAX,
                       path,
                       "must be a finite single-precision value");
      }
      bool count(std::int64_t value,
                 std::int64_t minimum,
                 std::int64_t maximum,
                 const Path& path,
                 const char* message) noexcept {
        return require(value >= minimum && value <= maximum, path, message);
      }
      bool label(const std::string_view text, const Path& path) noexcept {
        return require(
            !text.empty() && text.size() <= 63 && text.find('\0') == std::string_view::npos,
            path,
            "must be 1 to 63 bytes without NUL");
      }

     private:
      config::Error& error_;
      bool ok_ = true;
      Status status_ = success();
    };

    // Exact instants, as the sampled motion and the point scene compare query and knot
    // times (radio/knot_rules.hpp): epoch + offset_s without rounding. False when the offset
    // is not finite, exceeds 2^35 s or leaves the Epoch range (what the pipeline refuses as
    // not representable).
    using Instant = scene::detail::MotionInstant;
    bool instant(Epoch epoch, double offset_s, Instant& out) noexcept {
      return is_ok(scene::detail::motion_instant(epoch, offset_s, out));
    }

    // `path[index]`, built only if the check fails; `path` must outlive the returned Path.
    Path at(const std::string& path, std::size_t index) noexcept { return {path, index}; }

    bool finite3(Checker& check, const Vec3& value, const Path& path) {
      return check.require(
          std::isfinite(value[0]) && std::isfinite(value[1]) && std::isfinite(value[2]),
          path,
          "must be finite");
    }

    bool complex_finite(Checker& check, const Complex& value, const Path& path) {
      return check.require(std::isfinite(value[0]) && std::isfinite(value[1]),
                           path,
                           "must be finite");
    }

    bool jones(Checker& check, const std::array<Complex, 2>& value, const Path& path) {
      return check.require(
          std::isfinite(value[0][0]) && std::isfinite(value[0][1]) && std::isfinite(value[1][0]) &&
              std::isfinite(value[1][1]) &&
              (value[0][0] != 0 || value[0][1] != 0 || value[1][0] != 0 || value[1][1] != 0),
          path,
          "must be finite and nonzero");
    }

    // A mounting quaternion the antenna model normalizes: finite with a positive norm.
    bool mounting(Checker& check, const Quat& value, const Path& path) {
      const double norm = std::sqrt(value[0] * value[0] + value[1] * value[1] +
                                    value[2] * value[2] + value[3] * value[3]);
      return check.require(std::isfinite(norm) && norm > 0, path, "must be finite and nonzero");
    }

    // A knot time: finite, within 2^35 s of its reference and inside the Epoch range.
    bool representable(Checker& check, Epoch reference, double time_s, const Path& path) {
      Instant ignored;
      return check.require(instant(reference, time_s, ignored),
                           path,
                           "must be finite, within 2^35 s of the reference and in the Epoch "
                           "range");
    }

    bool identity(const Quat& value) {
      return value[0] == 1 && value[1] == 0 && value[2] == 0 && value[3] == 0;
    }

    template <class T>
    std::vector<T> copy(std::span<const T> values) {
      return {values.begin(), values.end()};
    }

    // Run `body` and turn an allocation failure into out_of_memory.
    template <class Body>
    Status guarded(config::Error& error, Body&& body) noexcept {
      try {
        return body();
      } catch (const std::bad_alloc&) {
        std::snprintf(error.path, sizeof(error.path), "%s", "");
        std::snprintf(error.message, sizeof(error.message), "%s", "out of memory");
        return failure(StatusCode::out_of_memory, "the Simulator is out of memory");
      } catch (...) {
        std::snprintf(error.path, sizeof(error.path), "%s", "");
        std::snprintf(error.message, sizeof(error.message), "%s", "unexpected failure");
        return failure(StatusCode::internal, "unexpected Simulator failure");
      }
    }

    // Explicit pulse times, under the typed rules (stricter than the timeline's): one per pulse,
    // finite, the first at or after 0, strictly increasing, without PRF, staggered pattern,
    // history pulses or jitter, and a dwell end (explicit_end, rounded to the nanosecond as the
    // next dwell's start is) after the last pulse, so consecutive dwells never overlap. In the
    // frequency domain a pulse has no receive window to end a dwell, so the times must be
    // uniform (uniform_times), whose end is the next interval.
    void check_explicit_times(Checker& c, const Timing& in, bool frequency) {
      const std::string p = "timing.";
      const std::string times_path = p + "pulse_times_s";
      c.require(in.prf_hz == 0, p + "prf_hz", "must be 0 with explicit pulse_times_s");
      c.require(in.pri_pattern_s.empty(),
                p + "pri_pattern_s",
                "is exclusive with explicit pulse_times_s");
      c.require(static_cast<std::int64_t>(in.pulse_times_s.size()) == in.pulses,
                p + "pulses",
                "must equal the number of pulse_times_s");
      for (std::size_t i = 0; i < in.pulse_times_s.size(); ++i) {
        const double time_s = in.pulse_times_s[i];
        if (!c.finite(time_s, at(times_path, i))) break;
        if (i == 0)
          c.require(time_s >= 0, at(times_path, i), "must be at or after the dwell's start (0)");
        else
          c.require(time_s > in.pulse_times_s[i - 1], at(times_path, i), "must increase strictly");
      }
      if (in.history_pulses != 0)
        c.fail(p + "history_pulses",
               "history pulses need generated timing, not explicit pulse_times_s",
               StatusCode::not_supported);
      if (in.jitter_bound_s != 0)
        c.fail(p + "jitter_bound_s",
               "jitter applies to generated timing, not explicit pulse_times_s",
               StatusCode::not_supported);
      if (!c.ok()) return;
      double pri_s = 0;
      if (frequency && !uniform_times(in.pulse_times_s, pri_s)) {
        c.fail(times_path,
               "in the frequency domain explicit pulse_times_s must be uniform (two or more, "
               "every interval within 64 ulp of the first): a pulse has no receive window to "
               "end the dwell",
               StatusCode::not_supported);
        return;
      }
      double end_s = 0;
      const bool representable =
          explicit_end(in.pulse_times_s, in.sample_delay_s, in.samples, in.sample_rate_hz, end_s);
      const double last_s = in.pulse_times_s.back();
      c.require(representable && static_cast<double>(std::llround(end_s * 1e9)) * 1e-9 > last_s,
                times_path,
                "the dwell must end (rounded to the nanosecond) after its last pulse: the end is "
                "last + (t1 - t0) for uniform times, else last + sample_delay_s + samples / "
                "sample_rate_hz");
    }

    // Pulse-Doppler and SAR timing. In the frequency domain (`frequency`) the samples are
    // frequency steps: the scenario forbids a sample rate and delay there (0 means absent),
    // and the stepped-frequency timeline takes fixed-PRF or explicit times only, without
    // jitter (its seed is not read).
    void check_pulse_timing(Checker& c, const Timing& in, bool frequency) {
      const std::string p = "timing.";
      const std::string ids_path = p + "transmission_ids", pattern_path = p + "pri_pattern_s";
      if (!in.pulse_times_s.empty())
        check_explicit_times(c, in, frequency);
      else if (in.pri_pattern_s.empty())
        c.positive(in.prf_hz, p + "prf_hz");
      else if (frequency)
        c.fail(pattern_path,
               "the frequency domain has no staggered PRI: the stepped-frequency timeline takes "
               "fixed-PRF or explicit times",
               StatusCode::not_supported);
      else
        c.require(in.prf_hz == 0, p + "prf_hz", "must be 0 with a staggered pri_pattern_s");
      c.count(in.pulses, 1, kInt32Max, p + "pulses", "must be 1 to 2^31-1");
      c.count(in.samples, 1, kInt32Max, p + "samples", "must be 1 to 2^31-1");
      if (frequency) {
        c.require(in.sample_rate_hz == 0,
                  p + "sample_rate_hz",
                  "must be 0: the frequency domain samples frequency (sar.frequency_step_hz)");
        c.require(in.sample_delay_s == 0,
                  p + "sample_delay_s",
                  "must be 0: the frequency domain samples frequency (sar.frequency_step_hz)");
        if (in.jitter_bound_s != 0)
          c.fail(p + "jitter_bound_s",
                 "the frequency domain has no pulse jitter",
                 StatusCode::not_supported);
      } else {
        c.positive(in.sample_rate_hz, p + "sample_rate_hz");
        c.finite(in.sample_delay_s, p + "sample_delay_s");
      }
      c.count(in.history_pulses,
              0,
              kInt32Max - 1 - std::max<std::int64_t>(in.pulses, 0),
              p + "history_pulses",
              "must be at least 0, with pulses + history_pulses + 1 at most 2^31-1");
      if (!in.transmission_ids.empty()) {
        c.require(static_cast<std::int64_t>(in.transmission_ids.size()) == in.pulses,
                  p + "transmission_ids",
                  "must hold one ID per pulse");
        std::vector<std::int64_t> sorted(in.transmission_ids.begin(), in.transmission_ids.end());
        for (std::size_t i = 0; i < sorted.size(); ++i)
          c.require(sorted[i] >= 1, at(ids_path, i), "must be at least 1");
        std::sort(sorted.begin(), sorted.end());
        c.require(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end(),
                  p + "transmission_ids",
                  "must be distinct");
      }
      c.count(in.first_window, 0, kInt64Max, p + "first_window", "must be at least 0");
      c.count(in.collection_id, 1, kInt64Max, p + "collection_id", "must be at least 1");
      c.require(in.pri_pattern_s.size() <= 64, p + "pri_pattern_s", "must hold 1 to 64 intervals");
      for (std::size_t i = 0; i < in.pri_pattern_s.size(); ++i)
        c.positive(in.pri_pattern_s[i], at(pattern_path, i));
      if (frequency) return;
      c.at_least(in.jitter_bound_s, 0, p + "jitter_bound_s", "must be finite and at least 0");
      c.count(in.jitter_seed, 0, kInt64Max, p + "jitter_seed", "must be at least 0");
    }

    // The timing keys an FMCW scenario reads (radar.prf_hz, the ramp rate of a sawtooth and of
    // a triangle), and the ones it forbids. The jitter seed is not read.
    void check_ramp_timing(Checker& c, const Timing& in) {
      const std::string p = "timing.";
      c.positive(in.prf_hz, p + "prf_hz");
      c.count(in.pulses, 1, kInt32Max, p + "pulses", "must be 1 to 2^31-1");
      c.count(in.samples, 1, kInt32Max, p + "samples", "must be 1 to 2^31-1");
      c.positive(in.sample_rate_hz, p + "sample_rate_hz");
      c.at_least(in.sample_delay_s,
                 0,
                 p + "sample_delay_s",
                 "must be finite and at least 0: Mode::fmcw samples within each ramp, at or "
                 "after its start");
      c.require(in.history_pulses == 0,
                p + "history_pulses",
                "Mode::fmcw has no history pulses; use ramp.history_ramps");
      c.require(in.transmission_ids.empty(),
                p + "transmission_ids",
                "Mode::fmcw transmission IDs are the ramp IDs, from timing.first_window on");
      c.count(in.first_window,
              0,
              kInt64Max,
              p + "first_window",
              "must be at least 0 (the first ramp ID; 0 is read as 1)");
      c.count(in.collection_id, 1, kInt64Max, p + "collection_id", "must be at least 1");
      if (!in.pri_pattern_s.empty())
        c.fail(p + "pri_pattern_s",
               "Mode::fmcw has no staggered PRI: the ramps follow ramp and timing.prf_hz",
               StatusCode::not_supported);
      if (in.jitter_bound_s != 0)
        c.fail(p + "jitter_bound_s", "Mode::fmcw has no pulse jitter", StatusCode::not_supported);
      if (!in.pulse_times_s.empty())
        c.fail(p + "pulse_times_s",
               "Mode::fmcw has no explicit pulse times: the dechirped timeline takes none",
               StatusCode::not_supported);
    }

    void check_timing(Checker& c, const Timing& in, Mode mode, SampleDomain domain) {
      if (mode == Mode::fmcw)
        check_ramp_timing(c, in);
      else
        check_pulse_timing(c, in, mode == Mode::sar && domain == SampleDomain::frequency);
    }

    // The transmitter, and the pulse that `family` names. FMCW transmits the ramp, so it reads
    // the transmitter only and skips the family's fields; the fmcw family is refused in every
    // mode. The frequency domain synthesizes every pulsed family but gaussian, and ideal_fd
    // exists there only ("waveform and signal domain differ", as synthesis refuses them).
    void check_waveform(Checker& c, const Waveform& in, Mode mode, SampleDomain domain) {
      const bool frequency = mode == Mode::sar && domain == SampleDomain::frequency;
      const std::string p = "waveform.";
      const std::string chips_path = p + "chips";
      c.require(std::isfinite(in.carrier_hz) && in.carrier_hz > 0 && in.carrier_hz <= 1e12,
                p + "carrier_hz",
                "must be above 0 and at most 1e12");
      c.require(
          std::isfinite(in.peak_power_w) && in.peak_power_w >= 0 && in.peak_power_w <= FLT_MAX,
          p + "peak_power_w",
          "must be at least 0 and a finite single-precision value");
      c.at_least(in.tx_loss, 1, p + "tx_loss", "must be finite and at least 1");
      const auto setup_bytes = [&] {
        c.count(in.maximum_setup_bytes, 0, kInt64Max, p + "maximum_setup_bytes", "must be >= 0");
      };
      if (in.family == WaveformFamily::ideal_fd && !frequency)
        c.fail(p + "family",
               "ideal_fd is the frequency domain's pulse: Mode::sar with "
               "SampleDomain::frequency only",
               StatusCode::not_supported);
      if (in.family == WaveformFamily::gaussian && frequency)
        c.fail(p + "family",
               "the frequency domain does not synthesize the gaussian pulse",
               StatusCode::not_supported);
      if (mode == Mode::fmcw && in.family != WaveformFamily::fmcw) return;
      switch (in.family) {
        case WaveformFamily::lfm:
          c.positive(in.duration_s, p + "duration_s");
          c.finite(in.bandwidth_hz, p + "bandwidth_hz");
          break;
        case WaveformFamily::gaussian:
          c.positive(in.sigma_s, p + "sigma_s");
          c.require(
              std::isfinite(in.support_sigma) && in.support_sigma > 0 && in.support_sigma <= 8,
              p + "support_sigma",
              "must be above 0 and at most 8");
          break;
        case WaveformFamily::rectangular:
          c.positive(in.duration_s, p + "duration_s");
          c.finite(in.support_origin_s, p + "support_origin_s");
          break;
        case WaveformFamily::barker13:
          c.positive(in.chip_duration_s, p + "chip_duration_s");
          c.finite(in.support_origin_s, p + "support_origin_s");
          break;
        case WaveformFamily::phase_code:
          c.positive(in.chip_duration_s, p + "chip_duration_s");
          c.finite(in.support_origin_s, p + "support_origin_s");
          c.require(!in.chips.empty() && static_cast<std::int64_t>(in.chips.size()) <= kInt32Max,
                    p + "chips",
                    "must hold 1 to 2^31-1 chips");
          for (std::size_t i = 0; i < in.chips.size(); ++i) {
            const double norm = std::hypot(in.chips[i][0], in.chips[i][1]);
            c.require(std::isfinite(norm) && std::abs(norm - 1) <= 1e-12,
                      at(chips_path, i),
                      "must have unit magnitude within 1e-12");
          }
          break;
        case WaveformFamily::barker:
          c.require(in.chip_count == 2 || in.chip_count == 3 || in.chip_count == 4 ||
                        in.chip_count == 5 || in.chip_count == 7 || in.chip_count == 11 ||
                        in.chip_count == 13,
                    p + "chip_count",
                    "must be 2, 3, 4, 5, 7, 11 or 13");
          c.positive(in.chip_duration_s, p + "chip_duration_s");
          c.finite(in.support_origin_s, p + "support_origin_s");
          setup_bytes();
          break;
        case WaveformFamily::polyphase:
          c.require(in.code <= PolyphaseCode::zadoff_chu, p + "code", "is not a polyphase code");
          c.count(in.chip_count, 1, kInt32Max, p + "chip_count", "must be 1 to 2^31-1");
          c.positive(in.chip_duration_s, p + "chip_duration_s");
          c.finite(in.support_origin_s, p + "support_origin_s");
          setup_bytes();
          break;
        case WaveformFamily::stepped_fm:
          c.positive(in.sample_rate_hz, p + "sample_rate_hz");
          c.count(in.num_steps, 1, kInt64Max, p + "num_steps", "must be at least 1");
          c.positive(in.step_duration_s, p + "step_duration_s");
          c.finite(in.frequency_step_hz, p + "frequency_step_hz");
          c.finite(in.start_frequency_hz, p + "start_frequency_hz");
          c.finite(in.frequency_offset_hz, p + "frequency_offset_hz");
          setup_bytes();
          break;
        case WaveformFamily::fmcw:
          c.fail(p + "family",
                 "FMCW is selected by SimulatorConfig::mode, not by the pulsed waveform's family",
                 StatusCode::not_supported);
          break;
        case WaveformFamily::ideal_fd:
          c.positive(in.pulse_energy_s, p + "pulse_energy_s");
          break;
        default:
          c.fail(p + "family", "is not a waveform family");
      }
    }

    void check_axis(Checker& c,
                    std::span<const double> nodes,
                    double limit,
                    const std::string& path) {
      if (!c.require(nodes.size() >= 2 && nodes.size() <= 4096, path, "must hold 2 to 4096 nodes"))
        return;
      for (std::size_t i = 0; i < nodes.size(); ++i) {
        c.require(std::isfinite(nodes[i]) && nodes[i] >= -limit && nodes[i] <= limit,
                  at(path, i),
                  "is outside the axis range");
        if (i) c.require(nodes[i] > nodes[i - 1], at(path, i), "must increase strictly");
      }
    }

    bool field_value(Checker& c, const Complex& value, const Path& path) {
      return c.require(std::isfinite(value[0]) && std::isfinite(value[1]) &&
                           std::abs(value[0]) <= 1e6 && std::abs(value[1]) <= 1e6,
                       path,
                       "components must be in [-1e6, 1e6]");
    }

    void check_pattern(Checker& c, const AntennaPattern& in, const std::string& p) {
      c.at_least(in.power_gain, 0, p + "power_gain", "must be finite and at least 0");
      const auto family_fields = [&](bool isotropic_allowed) {
        switch (in.family) {
          case PatternFamily::gaussian:
            c.positive(in.az_beamwidth_rad, p + "az_beamwidth_rad");
            c.positive(in.el_beamwidth_rad, p + "el_beamwidth_rad");
            break;
          case PatternFamily::sinc:
            c.positive(in.az_null_rad, p + "az_null_rad");
            c.positive(in.el_null_rad, p + "el_null_rad");
            break;
          case PatternFamily::cos_n:
            c.at_least(in.az_exponent, 0, p + "az_exponent", "must be finite and at least 0");
            c.at_least(in.el_exponent, 0, p + "el_exponent", "must be finite and at least 0");
            break;
          case PatternFamily::isotropic:
            c.require(isotropic_allowed,
                      p + "family",
                      "isotropic is a family of the polarized antenna only");
            break;
          default:
            c.fail(p + "family", "is not a pattern family");
        }
      };
      switch (in.type) {
        case AntennaType::isotropic:
          c.require(identity(in.pattern_to_body),
                    p + "pattern_to_body",
                    "an isotropic antenna has no mounting");
          return;
        case AntennaType::analytic:
          family_fields(false);
          break;
        case AntennaType::polarized:
          family_fields(true);
          switch (in.polarization.kind) {
            case PolarizationKind::h:
            case PolarizationKind::v:
            case PolarizationKind::rhc:
            case PolarizationKind::lhc:
              break;
            case PolarizationKind::slant:
              c.finite(in.polarization.angle_rad, p + "polarization.angle_rad");
              break;
            case PolarizationKind::explicit_jones:
              jones(c, in.polarization.jones, p + "polarization.jones");
              break;
            default:
              c.fail(p + "polarization.kind", "is not a polarization kind");
          }
          break;
        case AntennaType::table: {
          const AntennaTable& t = in.table;
          c.require(in.power_gain <= 1e12, p + "power_gain", "must be at most 1e12");
          c.require(std::isfinite(t.reference_frequency_hz) && t.reference_frequency_hz >= 1 &&
                        t.reference_frequency_hz <= 1e12,
                    p + "table.reference_frequency_hz",
                    "must be in [1, 1e12]");
          check_axis(c, t.azimuth_rad, std::numbers::pi, p + "table.azimuth_rad");
          check_axis(c, t.elevation_rad, std::numbers::pi / 2, p + "table.elevation_rad");
          const std::size_t cells = t.azimuth_rad.size() * t.elevation_rad.size();
          for (const auto& [field, name] :
               {std::pair{t.field_h, "table.field_h"}, std::pair{t.field_v, "table.field_v"}}) {
            const std::string field_path = p + name;
            if (!c.require(field.size() == cells,
                           field_path,
                           "must hold one value per elevation and azimuth node"))
              continue;
            for (std::size_t i = 0; i < field.size(); ++i)
              field_value(c, field[i], at(field_path, i));
          }
          field_value(c, t.outside_h, p + "table.outside_h");
          field_value(c, t.outside_v, p + "table.outside_v");
          break;
        }
        default:
          c.fail(p + "type", "is not an antenna type");
          return;
      }
      mounting(c, in.pattern_to_body, p + "pattern_to_body");
    }

    void check_antenna(Checker& c, const Antenna& in) {
      check_pattern(c, in.transmit, "antenna.transmit.");
      check_pattern(c, in.receive, "antenna.receive.");
      if (in.array) {
        const auto& rows = in.array->rx_offsets_body_m;
        const std::string rows_path = "antenna.array.rx_offsets_body_m";
        c.require(!rows.empty() && rows.size() <= 64,
                  "antenna.array.rx_offsets_body_m",
                  "must hold 1 to 64 rows");
        for (std::size_t i = 0; i < rows.size(); ++i)
          for (const double value : rows[i]) c.finite_float(value, at(rows_path, i));
        if (in.array->tx_offset_body_m)
          for (const double value : *in.array->tx_offset_body_m)
            c.finite_float(value, "antenna.array.tx_offset_body_m");
        const auto& transmit = in.array->tx_offsets_body_m;
        const std::string transmit_path = "antenna.array.tx_offsets_body_m";
        if (!transmit.empty()) {
          c.require(!in.array->tx_offset_body_m,
                    transmit_path,
                    "and antenna.array.tx_offset_body_m are exclusive: give one of them");
          c.require(transmit.size() <= 64, transmit_path, "must hold 1 to 64 rows");
          for (std::size_t i = 0; i < transmit.size(); ++i)
            for (const double value : transmit[i]) c.finite_float(value, at(transmit_path, i));
        }
      }
      if (in.nominal_rx_jones) jones(c, *in.nominal_rx_jones, "antenna.nominal_rx_jones");
    }

    void check_receiver(Checker& c, const Receiver& in) {
      const std::string p = "receiver.";
      const std::string phase_path = p + "phase_error.phase_rad", blanks_path = p + "blanks_s";
      const bool hardware = receiver_hardware_available();
      if (in.gate_s)
        c.require(std::isfinite((*in.gate_s)[0]) && std::isfinite((*in.gate_s)[1]) &&
                      (*in.gate_s)[0] < (*in.gate_s)[1],
                  p + "gate_s",
                  "must be finite with begin before end");
      if (in.stc) {
        if (!hardware)
          c.fail(p + "stc",
                 "needs the receiver hardware effects, which this build omits",
                 StatusCode::not_supported);
        c.positive(in.stc->range_m, p + "stc.range_m");
        c.positive(in.stc->exponent, p + "stc.exponent");
        c.at_least(in.stc->max_attenuation_db,
                   0,
                   p + "stc.max_attenuation_db",
                   "must be finite and at least 0");
      }
      if (in.noise) {
        const Noise& n = *in.noise;
        c.at_least(n.system_loss, 1, p + "noise.system_loss", "must be finite and at least 1");
        switch (n.mode) {
          case NoiseMode::off:
            break;
          case NoiseMode::hardware:
            c.at_least(n.temperature_k, 0, p + "noise.temperature_k", "must be finite and >= 0");
            c.at_least(n.noise_factor, 1, p + "noise.noise_factor", "must be finite and >= 1");
            if (n.bandwidth_hz) c.positive(*n.bandwidth_hz, p + "noise.bandwidth_hz");
            break;
          case NoiseMode::rms:
            c.at_least(n.rms_sqrt_w, 0, p + "noise.rms_sqrt_w", "must be finite and >= 0");
            break;
          default:
            c.fail(p + "noise.mode", "is not a noise mode");
        }
      }
      if (in.phase_error) {
        const PhaseError& e = *in.phase_error;
        if (e.mode == PhaseErrorMode::polynomial) {
          c.finite(e.quadratic_rad, p + "phase_error.quadratic_rad");
          c.finite(e.cubic_rad, p + "phase_error.cubic_rad");
        } else if (e.mode == PhaseErrorMode::table) {
          c.require(!e.phase_rad.empty(), p + "phase_error.phase_rad", "must not be empty");
          for (std::size_t i = 0; i < e.phase_rad.size(); ++i)
            c.finite(e.phase_rad[i], at(phase_path, i));
          c.label(e.source_id, p + "phase_error.source_id");
        } else
          c.fail(p + "phase_error.mode", "is not a phase-error mode");
      }
      if (in.filter) {
        if (!hardware)
          c.fail(p + "filter",
                 "needs the receiver hardware effects, which this build omits",
                 StatusCode::not_supported);
        c.require(in.filter->family <= FilterFamily::bessel, p + "filter.family", "is unknown");
        c.count(in.filter->order, 1, 10, p + "filter.order", "must be 1 to 10");
        if (in.filter->cutoff_hz) c.positive(*in.filter->cutoff_hz, p + "filter.cutoff_hz");
        if (in.filter->ripple_db) c.positive(*in.filter->ripple_db, p + "filter.ripple_db");
      }
      if (in.gain) c.normal_float(*in.gain, p + "gain");
      if (in.iq) {
        c.normal_float(in.iq->gain_i, p + "iq.gain_i");
        c.normal_float(in.iq->gain_q, p + "iq.gain_q");
        c.finite(in.iq->quadrature_error_rad, p + "iq.quadrature_error_rad");
      }
      if (in.dc_sqrt_w) {
        c.finite_float((*in.dc_sqrt_w)[0], p + "dc_sqrt_w");
        c.finite_float((*in.dc_sqrt_w)[1], p + "dc_sqrt_w");
      }
      if (in.adc) {
        if (!hardware)
          c.fail(p + "adc",
                 "needs the receiver hardware effects, which this build omits",
                 StatusCode::not_supported);
        c.count(in.adc->bits, 2, 24, p + "adc.bits", "must be 2 to 24");
        const int scales = static_cast<int>(in.adc->noise_lsb.has_value()) +
                           static_cast<int>(in.adc->headroom_db.has_value()) +
                           static_cast<int>(in.adc->full_scale_sqrt_w.has_value());
        c.require(scales <= 1, p + "adc", "takes at most one of its scales");
        if (in.adc->noise_lsb) c.positive(*in.adc->noise_lsb, p + "adc.noise_lsb");
        if (in.adc->headroom_db) c.positive(*in.adc->headroom_db, p + "adc.headroom_db");
        if (in.adc->full_scale_sqrt_w)
          c.positive(*in.adc->full_scale_sqrt_w, p + "adc.full_scale_sqrt_w");
      }
      if (in.correction) {
        const Complex& k = in.correction->coefficient;
        c.require(std::isfinite(k[0]) && std::isfinite(k[1]) && (k[0] != 0 || k[1] != 0),
                  p + "correction.coefficient",
                  "must be finite and nonzero");
        c.label(in.correction->id, p + "correction.id");
      }
      for (std::size_t i = 0; i < in.blanks_s.size(); ++i) {
        const Complex& interval = in.blanks_s[i];
        c.require(
            std::isfinite(interval[0]) && std::isfinite(interval[1]) && interval[0] < interval[1],
            at(blanks_path, i),
            "must be finite with begin before end");
        if (i)
          c.require(in.blanks_s[i - 1][1] <= interval[0],
                    at(blanks_path, i),
                    "must be sorted and disjoint");
      }
    }

    // Knots whose cubic Hermite stays finite between them, by the bound of the point scene
    // and the sampled platform (knot_interpolation_bounded). `velocities` are the given or
    // derived ones.
    void interpolation_bounded(Checker& c,
                               std::span<const double> times,
                               std::span<const Vec3> positions,
                               std::span<const Vec3> velocities,
                               const std::string& path) {
      for (std::size_t k = 0; k + 1 < positions.size() && c.ok(); ++k)
        c.require(scene::detail::knot_interpolation_bounded(times[k],
                                                            times[k + 1],
                                                            positions[k].data(),
                                                            positions[k + 1].data(),
                                                            velocities[k].data(),
                                                            velocities[k + 1].data()),
                  at(path, k + 1),
                  "is too large for the interpolation from the previous knot: |position|, "
                  "|position| / interval, |velocity| and interval x |velocity| must be at "
                  "most DBL_MAX / 8");
    }

    // Knots within the typed bounds (kSpeedBound, kPositionBound in internal.hpp): every
    // position component, every velocity component (given, at `velocity_path`, or derived,
    // named at the position), and every interval's mean velocity (position change over the
    // interval), named at the later knot's position.
    void knots_bounded(Checker& c,
                       std::span<const double> times,
                       std::span<const Vec3> positions,
                       std::span<const Vec3> velocities,
                       bool given,
                       const std::string& position_path,
                       const std::string& velocity_path) {
      for (std::size_t k = 0; k < positions.size() && c.ok(); ++k) {
        bool inside = true, slow = true, steady = true;
        for (std::size_t j = 0; j < 3; ++j) {
          inside = inside && std::abs(positions[k][j]) <= kPositionBound;
          slow = slow && std::abs(velocities[k][j]) <= kSpeedBound;
          if (k)
            steady = steady && std::abs((positions[k][j] - positions[k - 1][j]) /
                                        (times[k] - times[k - 1])) <= kSpeedBound;
        }
        c.require(inside,
                  at(position_path, k),
                  "has a component above half the largest single-precision value (the "
                  "pipeline's point carriers take positions in single precision)");
        c.require(slow,
                  given ? at(velocity_path, k) : at(position_path, k),
                  given ? "has a component above the speed of light"
                        : "gives a derived velocity with a component above the speed of light");
        c.require(steady,
                  at(position_path, k),
                  "moves from the previous knot faster than the speed of light (a mean "
                  "velocity component above it)");
      }
    }

    // The slerp angular velocity between consecutive attitudes must be finite (with a factor
    // of four to spare), as the sampled platform computes it (knot_rate_bounded). The
    // attitudes have passed the norm check.
    void slerp_rates_finite(Checker& c,
                            std::span<const double> times,
                            std::span<const Quat> attitudes,
                            const std::string& path) {
      Quat start{}, end{};
      for (std::size_t k = 0; k + 1 < attitudes.size() && c.ok(); ++k) {
        (void)scene::detail::knot_attitude(attitudes[k].data(), start);
        (void)scene::detail::knot_attitude(attitudes[k + 1].data(), end);
        c.require(scene::detail::knot_rate_bounded(start, end, times[k + 1] - times[k]),
                  at(path, k + 1),
                  "turns too fast from the previous knot: the angular velocity is not finite");
      }
    }

    void check_trajectory(Checker& c, const PlatformTrajectory& in, const std::string& p) {
      const std::size_t knots = in.times.times_s.size();
      const std::string times_path = p + "times.times_s", position_path = p + "position_m",
                        velocity_path = p + "velocity_m_s", attitude_path = p + "attitude";
      for (std::size_t i = 0; i < knots; ++i) {
        representable(c, in.times.reference, in.times.times_s[i], at(times_path, i));
        if (i)
          c.require(in.times.times_s[i] > in.times.times_s[i - 1],
                    at(times_path, i),
                    "must increase strictly");
      }
      c.require(knots <= static_cast<std::size_t>(kInt32Max),
                p + "times.times_s",
                "too many knots");
      c.require(in.position_m.size() == knots, p + "position_m", "must hold one row per knot");
      for (std::size_t i = 0; i < in.position_m.size(); ++i)
        finite3(c, in.position_m[i], at(position_path, i));
      c.require(in.velocity_m_s.empty() || in.velocity_m_s.size() == knots,
                p + "velocity_m_s",
                "must be empty or hold one row per knot");
      for (std::size_t i = 0; i < in.velocity_m_s.size(); ++i)
        finite3(c, in.velocity_m_s[i], at(velocity_path, i));
      if (c.ok() && in.velocity_m_s.empty()) {
        std::vector<Vec3> derived;
        c.require(derive_velocities(in.times.times_s, in.position_m, derived),
                  p + "position_m",
                  "gives a derived velocity that is not finite");
        if (c.ok())
          interpolation_bounded(c, in.times.times_s, in.position_m, derived, p + "position_m");
        if (c.ok())
          knots_bounded(c,
                        in.times.times_s,
                        in.position_m,
                        derived,
                        false,
                        position_path,
                        velocity_path);
      } else if (c.ok()) {
        interpolation_bounded(c,
                              in.times.times_s,
                              in.position_m,
                              in.velocity_m_s,
                              p + "position_m");
        if (c.ok())
          knots_bounded(c,
                        in.times.times_s,
                        in.position_m,
                        in.velocity_m_s,
                        true,
                        position_path,
                        velocity_path);
      }
      c.require(in.attitude.empty() || in.attitude.size() == knots,
                p + "attitude",
                "must be empty or hold one row per knot");
      for (std::size_t i = 0; i < in.attitude.size(); ++i) {
        Quat unit{};
        c.require(is_ok(scene::detail::knot_attitude(in.attitude[i].data(), unit)),
                  at(attitude_path, i),
                  "must have a norm within 1e-3 of 1");
      }
      if (c.ok() && in.attitude.size() == knots)
        slerp_rates_finite(c, in.times.times_s, in.attitude, p + "attitude");
    }

    // A position within kPositionBound in every component.
    void bounded_position(Checker& c, const Vec3& position, const std::string& path) {
      c.require(
          std::ranges::all_of(position, [](double v) { return std::abs(v) <= kPositionBound; }),
          path,
          "has a component above half the largest single-precision value");
    }

    // One motion model, motions[index] of `count`, as its model checks its params
    // (docs/reference/simulation/plugins/simulation.md): the fields its kind reads, and for an
    // oscillation or a seakeeping model a base that is another model. Cycles are check_motions'; a
    // seakeeping model's values are its model's to read (own_seakeeping), after the numbers that a
    // param tree cannot carry.
    void check_motion(Checker& c, const MotionModel& in, std::size_t index, std::size_t count) {
      const std::string p = at(std::string("motions"), index).str() + ".";
      if (in.reference)
        c.count(in.reference->gps_ns, 0, kInt64Max, p + "reference", "must be at least 0");
      // A base on exactly the kinds that ride one, as the scenario's `base`.
      const auto based = [&] {
        if (!in.base) {
          c.fail(p + "base",
                 "an oscillation or a seakeeping model needs a base: the index of another "
                 "model of motions that it rides");
          return;
        }
        c.require(*in.base < count && *in.base != index,
                  p + "base",
                  "must name another model of motions");
      };
      if (in.kind == MotionKind::linear || in.kind == MotionKind::track ||
          in.kind == MotionKind::sampled)
        c.require(!in.base,
                  p + "base",
                  "only an oscillation or a seakeeping model has a base; leave it unset");
      switch (in.kind) {
        case MotionKind::linear: {
          finite3(c, in.position_m, p + "position_m");
          finite3(c, in.velocity_m_s, p + "velocity_m_s");
          bounded_position(c, in.position_m, p + "position_m");
          c.require(std::ranges::all_of(in.velocity_m_s,
                                        [](double v) { return std::abs(v) <= kSpeedBound; }),
                    p + "velocity_m_s",
                    "has a component above the speed of light");
          Quat unit{};
          c.require(is_ok(scene::detail::knot_attitude(in.attitude.data(), unit)),
                    p + "attitude",
                    "must have a norm within 1e-3 of 1");
          return;
        }
        case MotionKind::track: {
          finite3(c, in.position_m, p + "position_m");
          bounded_position(c, in.position_m, p + "position_m");
          c.finite(in.heading_rad, p + "heading_rad");
          const auto slow = [&](double speed, const std::string& path) {
            c.require(speed <= kSpeedBound, path, "is above the speed of light");
          };
          switch (in.track) {
            case TrackKind::stationary:
              return;
            case TrackKind::constant_velocity:
              c.at_least(in.speed_m_s, 0, p + "speed_m_s", "must be finite and at least 0");
              slow(in.speed_m_s, p + "speed_m_s");
              return;
            case TrackKind::constant_turn_rate:
              c.at_least(in.speed_m_s, 0, p + "speed_m_s", "must be finite and at least 0");
              c.finite(in.turn_rate_rad_s, p + "turn_rate_rad_s");
              slow(in.speed_m_s, p + "speed_m_s");
              return;
            case TrackKind::serpentine:
              c.positive(in.speed_m_s, p + "speed_m_s");
              c.finite(in.lateral_amplitude_m, p + "lateral_amplitude_m");
              c.positive(in.wavelength_m, p + "wavelength_m");
              c.finite(in.phase_rad, p + "phase_rad");
              // The weave's speed peaks at speed sqrt(1 + (A 2 pi / wavelength)^2).
              if (c.ok())
                slow(in.speed_m_s * std::hypot(1.0,
                                               in.lateral_amplitude_m * 2 * std::numbers::pi /
                                                   in.wavelength_m),
                     p + "lateral_amplitude_m");
              return;
          }
        }
          c.fail(p + "track", "is not a track kind");
          return;
        case MotionKind::oscillation: {
          based();
          const std::span<const Sinusoid> lists[] =
              {in.surge, in.sway, in.heave, in.roll, in.pitch, in.yaw};
          static constexpr const char* kNames[] =
              {"surge", "sway", "heave", "roll", "pitch", "yaw"};
          for (std::size_t component = 0; component < 6; ++component) {
            const std::string list_path = p + kNames[component];
            c.require(lists[component].size() <= 64, list_path, "must hold 0 to 64 terms");
            for (std::size_t k = 0; k < lists[component].size(); ++k) {
              const std::string term = at(list_path, k).str() + ".";
              c.finite(lists[component][k].amplitude, term + "amplitude");
              c.positive(lists[component][k].period_s, term + "period_s");
              c.finite(lists[component][k].phase_rad, term + "phase_rad");
            }
          }
          return;
        }
        case MotionKind::sampled:
          c.require(!in.trajectory.times.times_s.empty(),
                    p + "trajectory.times.times_s",
                    "a sampled model needs at least one knot");
          check_trajectory(c, in.trajectory, p + "trajectory.");
          return;
        case MotionKind::seakeeping: {
          based();
          c.require(!in.reference,
                    p + "reference",
                    "a seakeeping model has no reference: its response table is anchored to "
                    "each dwell's start, and its base carries the reference of its track");
          const Seakeeping& k = in.seakeeping;
          const std::string h = p + "seakeeping.hull.";
          c.require(!k.method || *k.method <= SeakeepingMethod::rao,
                    p + "seakeeping.method",
                    "is not a seakeeping method");
          c.finite(k.hull.length_m, h + "length_m");
          c.finite(k.hull.beam_m, h + "beam_m");
          c.finite(k.hull.draft_m, h + "draft_m");
          finite3(c, k.hull.center_of_gravity_m, h + "center_of_gravity_m");
          const auto modes = [&](const HullModes& m, const std::string& path) {
            c.finite(m.heave, path + ".heave");
            c.finite(m.roll, path + ".roll");
            c.finite(m.pitch, path + ".pitch");
          };
          if (k.hull.natural_periods_s) modes(*k.hull.natural_periods_s, h + "natural_periods_s");
          if (k.hull.gm_t_m) c.finite(*k.hull.gm_t_m, h + "gm_t_m");
          if (k.hull.gm_l_m) c.finite(*k.hull.gm_l_m, h + "gm_l_m");
          modes(k.hull.damping_ratio, h + "damping_ratio");
          c.require(
              !k.hull.waterplane.shape || *k.hull.waterplane.shape <= WaterplaneShape::ellipse,
              h + "waterplane.shape",
              "is not a waterplane shape");
          if (k.step_s) c.finite(*k.step_s, p + "seakeeping.step_s");
          return;
        }
      }
      c.fail(p + "kind", "is not a motion kind");
    }

    // Every motion model, then the base chains of the oscillations and seakeeping models: none
    // may come back to itself.
    void check_motions(Checker& c, std::span<const MotionModel> motions) {
      for (std::size_t i = 0; i < motions.size() && c.ok(); ++i)
        check_motion(c, motions[i], i, motions.size());
      for (std::size_t i = 0; i < motions.size() && c.ok(); ++i) {
        std::size_t at_model = i;
        for (std::size_t step = 0; step < motions.size(); ++step) {
          const MotionModel& model = motions[at_model];
          if (model.kind != MotionKind::oscillation && model.kind != MotionKind::seakeeping) break;
          if (!model.base) break;
          at_model = *model.base;
          if (at_model == i) {
            c.fail(at(std::string("motions"), i).str() + ".base",
                   "its base chain comes back to this model (a cycle)");
            break;
          }
        }
      }
    }

    void check_targets(Checker& c, const TargetUpdate& in, std::size_t motions) {
      const std::size_t knots = in.times.times_s.size();
      const std::string times_path = "targets.times.times_s", targets_path = "targets.targets";
      for (std::size_t i = 0; i < knots; ++i) {
        representable(c, in.times.reference, in.times.times_s[i], at(times_path, i));
        if (i)
          c.require(in.times.times_s[i] > in.times.times_s[i - 1],
                    at(times_path, i),
                    "must increase strictly");
      }
      c.require(in.targets.empty() || knots >= 1, "targets.times.times_s", "needs a knot");
      c.require(knots <= static_cast<std::size_t>(kInt32Max), "targets.times.times_s", "too many");
      std::vector<Vec3> derived;  // reused across targets
      std::unordered_set<std::int64_t> silhouette_ids;
      for (std::size_t t = 0; t < in.targets.size(); ++t) {
        const TargetTrajectory& target = in.targets[t];
        const std::string p = at(targets_path, t).str() + ".";
        const std::string position_path = p + "position_m", velocity_path = p + "velocity_m_s";
        c.count(target.id, 1, kInt64Max, p + "id", "must be at least 1");
        c.at_least(target.rcs_sqm, 0, p + "rcs_sqm", "must be finite and at least 0");
        c.require(target.fluctuation <= Fluctuation::swerling_4, p + "fluctuation", "is unknown");
        complex_finite(c, target.coefficient, p + "coefficient");
        if (target.silhouette_area_m2)
          c.positive(*target.silhouette_area_m2, p + "silhouette_area_m2");
        c.require(target.position_m.size() == knots,
                  p + "position_m",
                  "must hold one row per knot");
        for (std::size_t i = 0; i < target.position_m.size(); ++i)
          finite3(c, target.position_m[i], at(position_path, i));
        c.require(target.velocity_m_s.empty() || target.velocity_m_s.size() == knots,
                  p + "velocity_m_s",
                  "must be empty or hold one row per knot");
        for (std::size_t i = 0; i < target.velocity_m_s.size(); ++i)
          finite3(c, target.velocity_m_s[i], at(velocity_path, i));
        if (c.ok() && target.velocity_m_s.empty()) {
          // The velocities the pipeline derives must be finite too.
          c.require(derive_velocities(in.times.times_s, target.position_m, derived),
                    p + "position_m",
                    "gives a derived velocity that is not finite");
          if (c.ok())
            interpolation_bounded(c,
                                  in.times.times_s,
                                  target.position_m,
                                  derived,
                                  p + "position_m");
          if (c.ok())
            knots_bounded(c,
                          in.times.times_s,
                          target.position_m,
                          derived,
                          false,
                          position_path,
                          velocity_path);
        } else if (c.ok()) {
          interpolation_bounded(c,
                                in.times.times_s,
                                target.position_m,
                                target.velocity_m_s,
                                p + "position_m");
          if (c.ok())
            knots_bounded(c,
                          in.times.times_s,
                          target.position_m,
                          target.velocity_m_s,
                          true,
                          position_path,
                          velocity_path);
        }
        // The forward-scatter model keys its lobes by target ID.
        if (target.silhouette_area_m2 && c.ok())
          c.require(silhouette_ids.insert(target.id).second,
                    p + "id",
                    "repeats the ID of another target with a silhouette area");
      }
      const std::string plain_path = "targets.plain";
      for (std::size_t t = 0; t < in.plain.size(); ++t) {
        const PlainTarget& target = in.plain[t];
        const std::string p = at(plain_path, t).str() + ".";
        c.count(target.id, 1, kInt64Max, p + "id", "must be at least 1");
        c.at_least(target.rcs_sqm, 0, p + "rcs_sqm", "must be finite and at least 0");
        c.require(target.fluctuation <= Fluctuation::swerling_4, p + "fluctuation", "is unknown");
        complex_finite(c, target.coefficient, p + "coefficient");
        if (target.silhouette_area_m2)
          c.positive(*target.silhouette_area_m2, p + "silhouette_area_m2");
        finite3(c, target.position_m, p + "position_m");
        finite3(c, target.velocity_m_s, p + "velocity_m_s");
        // The typed bounds (internal.hpp); its position over a dwell is check_motion_poses'.
        c.require(std::ranges::all_of(target.position_m,
                                      [](double v) { return std::abs(v) <= kPositionBound; }),
                  p + "position_m",
                  "has a component above half the largest single-precision value");
        c.require(std::ranges::all_of(target.velocity_m_s,
                                      [](double v) { return std::abs(v) <= kSpeedBound; }),
                  p + "velocity_m_s",
                  "has a component above the speed of light");
        if (target.body)
          c.require(*target.body < motions,
                    p + "body",
                    "must be an index into SimulatorConfig::motions");
        if (target.silhouette_area_m2 && c.ok())
          c.require(silhouette_ids.insert(target.id).second,
                    p + "id",
                    "repeats the ID of another target with a silhouette area");
      }
    }

    void check_advanced(Checker& c, const Advanced& in) {
      const std::string p = "advanced.";
      if (in.device_index != 0)
        c.fail(p + "device_index",
               "only logical device 0 is supported; select the GPU with CUDA_VISIBLE_DEVICES",
               StatusCode::not_supported);
      c.count(in.device_memory_budget_bytes,
              1,
              kInt64Max,
              p + "device_memory_budget_bytes",
              "must be at least 1");
      c.count(in.pinned_budget_bytes, 1, kInt64Max, p + "pinned_budget_bytes", "must be >= 1");
      c.count(in.host_budget_bytes, 1, kInt64Max, p + "host_budget_bytes", "must be >= 1");
      c.count(in.pulses_per_block,
              0,
              kMaximumBlockWindows,
              p + "pulses_per_block",
              "must be 0 to 512");
      c.count(in.radar_id,
              0,
              std::numeric_limits<std::uint32_t>::max(),
              p + "radar_id",
              "must be 0 to 2^32-1");
      if (in.propagation.type == PropagationType::constant_loss)
        c.at_least(in.propagation.one_way_power_loss,
                   1,
                   p + "propagation.one_way_power_loss",
                   "must be finite and at least 1");
      else
        c.require(in.propagation.type == PropagationType::vacuum,
                  p + "propagation.type",
                  "is unknown");
      c.require(in.synthesis.delay_sampling <= DelaySampling::integer_sample_hold &&
                    in.synthesis.motion <= PulseMotion::intra_pulse_velocity,
                p + "synthesis",
                "holds an unknown option");
    }

    // Refuses `seconds` at `path` unless it is a whole number of authoring samples
    // (radio/triangle_grid.hpp: the rule and message the scenario shares).
    void require_grid(Checker& c,
                      const char* path,
                      const char* what,
                      const char* key,
                      bool as_rate,
                      double seconds,
                      double rate_hz) {
      char message[512];
      if (!radio::detail::triangle_grid(what,
                                        key,
                                        "ramp.author_sample_rate_hz",
                                        as_rate,
                                        seconds,
                                        rate_hz,
                                        message,
                                        sizeof(message)))
        c.require(false, path, message);
    }

    // The FMCW ramps, as the scenario and the FMCW waveform check them: the law (duration,
    // slope and its sign, sweep, authoring rate) through radio::prepare_fmcw_chirp, and the
    // schedule keys on their own; the schedule against the timing is check_combination's.
    void check_ramp(Checker& c, const Ramp& in) {
      const std::string p = "ramp.";
      const std::string sequence_path = p + "tx_sequence";
      c.positive(in.duration_s, p + "duration_s");
      const bool known = in.sweep <= Sweep::triangle;
      c.require(known, p + "sweep", "is not a sweep");
      c.require(std::isfinite(in.slope_hz_per_s) && in.slope_hz_per_s != 0,
                p + "slope_hz_per_s",
                "must be finite and nonzero");
      const bool triangle = in.sweep == Sweep::triangle;
      if (known)
        c.require(in.sweep == Sweep::down ? in.slope_hz_per_s < 0 : in.slope_hz_per_s > 0,
                  p + "slope_hz_per_s",
                  in.sweep == Sweep::down ? "must be below 0 with Sweep::down"
                                          : "must be above 0 with Sweep::up and Sweep::triangle");
      if (triangle) {
        if (c.positive(in.author_sample_rate_hz, p + "author_sample_rate_hz") &&
            std::isfinite(in.duration_s) && in.duration_s > 0)
          require_grid(c,
                       "ramp.duration_s",
                       "a ramp",
                       "duration_s",
                       false,
                       in.duration_s,
                       in.author_sample_rate_hz);
      } else
        c.require(in.author_sample_rate_hz == 0,
                  p + "author_sample_rate_hz",
                  "must be 0: only Sweep::triangle is sampled on an authoring grid");
      c.finite(in.origin_s, p + "origin_s");
      c.count(in.history_ramps, 0, kInt32Max, p + "history_ramps", "must be 0 to 2^31-1");
      c.require(in.tx_sequence.size() <= 4096, sequence_path, "must hold 1 to 4096 entries");
      for (std::size_t i = 0; i < in.tx_sequence.size(); ++i)
        c.count(in.tx_sequence[i],
                0,
                kInt32Max,
                at(sequence_path, i),
                "must be a transmit antenna index, 0 to 2^31-1");
      if (!c.ok()) return;
      c.require(in.ddm_initial_phase_rad.empty() || !in.ddm_doppler_offsets.empty(),
                "ramp.ddm_initial_phase_rad",
                "requires DDM Doppler offsets");
      if (!c.ok()) return;
      RampData ramp;
      ramp.value = in;
      radio::FmcwChirp chirp{};
      c.require(is_ok(fmcw_chirp(ramp, chirp)),
                triangle ? p + "author_sample_rate_hz" : p + "slope_hz_per_s",
                triangle
                    ? "the FMCW waveform refuses the triangle: slope_hz_per_s x duration_s and "
                      "the last sampled up frequency must be at most half the authoring "
                      "rate, with at least one sample per ramp"
                    : "the FMCW waveform refuses the ramp law");
    }

    // The sea: the scenario allows it with modes pd and sar, as the only surface. It is checked
    // before the land clutter's and the terrain's values are read, so a sea together with an
    // invalid clutter or terrain value is refused at "sea", where the scenario, which reads the
    // clutter and the terrain before the sea, refuses the value. Two platforms are refused for it
    // by the bistatic rules (check_combination), as the scenario refuses a bistatic sea first, so
    // the caller skips this with two platforms.
    void sea_place(Checker& c, const SimulatorConfig& in) {
      if (!in.sea) return;
      if (in.mode == Mode::fmcw)
        c.fail("sea", "sea applies to Mode::pulse_doppler and Mode::sar");
      else if (in.clutter || in.terrain)
        c.fail("sea", "sea is exclusive with clutter and terrain: one surface per configuration");
    }

    // A platform moves by a motion model instead of knots: an index into the motions, not a
    // sampled model, and no knots with it.
    void platform_motions(Checker& check, const SimulatorConfig& in) {
      for (std::size_t i = 0; i < in.platforms.size() && check.ok(); ++i) {
        const std::optional<std::size_t>& motion = in.platforms[i].motion;
        if (!motion) continue;
        const std::string p = at(std::string("platforms"), i).str() + ".motion";
        if (!check.require(*motion < in.motions.size(),
                           p,
                           "must be an index into SimulatorConfig::motions"))
          break;
        check.require(in.motions[*motion].kind != MotionKind::sampled,
                      p,
                      "a platform moves by a linear, track, oscillation or seakeeping model: give "
                      "knots as its trajectory instead of a sampled model");
        check.require(in.platforms[i].trajectory.times.times_s.empty(),
                      p,
                      "is exclusive with knots in the platform's trajectory");
      }
    }

    // Two platforms: the roles and IDs, then the mode, which the scenario refuses for bistatic
    // other than pulse-Doppler before it reads any other value (its domain is then refused with
    // the mode: the frequency domain needs SAR); bistatic_rules repeats the rule later.
    void bistatic_pair(Checker& c, const SimulatorConfig& in, std::size_t transmitters) {
      c.require(transmitters == 1,
                "platforms[1].role",
                "two platforms take the roles transmitter and receiver, one each");
      c.require(in.platforms[1].entity_id != in.platforms[0].entity_id,
                "platforms[1].entity_id",
                "repeats the entity ID of platforms[0]");
      if (c.ok() && in.mode != Mode::pulse_doppler)
        c.fail("mode",
               "the bistatic geometry (a transmitter and a receiver platform) supports "
               "Mode::pulse_doppler only",
               StatusCode::not_supported);
    }

    // The bistatic geometry takes no scene content: the first present part is refused before
    // any value of it is read, in the scenario's order (after the mode, own_config's).
    void bistatic_content(Checker& c, const SimulatorConfig& in) {
      const std::pair<bool, const char*> parts[] = {{in.clutter.has_value(), "clutter"},
                                                    {in.terrain.has_value(), "terrain"},
                                                    {in.sea.has_value(), "sea"},
                                                    {!in.meshes.empty(), "meshes"},
                                                    {in.mesh_scene.has_value(), "mesh_scene"},
                                                    {in.wakes.has_value(), "wakes"}};
      for (const auto& [present, part] : parts)
        if (present) {
          c.fail(part,
                 "this scene content does not support the bistatic geometry",
                 StatusCode::not_supported);
          return;
        }
    }

    // The mode and the domain, as the scenario's `mode` and `domain` rules allow them: the
    // frequency domain with SAR only.
    void check_mode(Checker& c, Mode mode, SampleDomain domain) {
      switch (mode) {
        case Mode::pulse_doppler:
        case Mode::fmcw:
        case Mode::sar:
          break;
        default:
          c.fail("mode", "is not a mode");
      }
      switch (domain) {
        case SampleDomain::time:
          break;
        case SampleDomain::frequency:
          if (mode != Mode::sar)
            c.fail("domain", "the frequency domain applies only with Mode::sar");
          break;
        default:
          c.fail("domain", "is not a domain");
      }
    }

    // `in` with the defaults of sim::AntennaPattern in every field its type, family and
    // polarization kind do not read (the pipeline tree carries only the fields read; the
    // table's grid is owned separately, and its spans are left empty).
    AntennaPattern antenna_fields(const AntennaPattern& in) noexcept {
      AntennaPattern out;
      out.type = in.type;
      out.power_gain = in.power_gain;
      if (in.type == AntennaType::isotropic) return out;
      out.pattern_to_body = in.pattern_to_body;
      if (in.type == AntennaType::table) {
        out.table.reference_frequency_hz = in.table.reference_frequency_hz;
        out.table.outside_h = in.table.outside_h;
        out.table.outside_v = in.table.outside_v;
        return out;
      }
      out.family = in.family;
      switch (in.family) {
        case PatternFamily::gaussian:
          out.az_beamwidth_rad = in.az_beamwidth_rad;
          out.el_beamwidth_rad = in.el_beamwidth_rad;
          break;
        case PatternFamily::sinc:
          out.az_null_rad = in.az_null_rad;
          out.el_null_rad = in.el_null_rad;
          break;
        case PatternFamily::cos_n:
          out.az_exponent = in.az_exponent;
          out.el_exponent = in.el_exponent;
          break;
        case PatternFamily::isotropic:
          break;
      }
      if (in.type == AntennaType::polarized) {
        out.polarization.kind = in.polarization.kind;
        if (in.polarization.kind == PolarizationKind::slant)
          out.polarization.angle_rad = in.polarization.angle_rad;
        if (in.polarization.kind == PolarizationKind::explicit_jones)
          out.polarization.jones = in.polarization.jones;
      }
      return out;
    }

    bool same_bits(double a, double b) noexcept {
      return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
    }
    bool same_bits(std::span<const double> a, std::span<const double> b) noexcept {
      return std::ranges::equal(a, b, [](double x, double y) { return same_bits(x, y); });
    }
    bool same_bits(std::span<const Complex> a, std::span<const Complex> b) noexcept {
      return std::ranges::equal(a, b, [](const Complex& x, const Complex& y) {
        return same_bits(x[0], y[0]) && same_bits(x[1], y[1]);
      });
    }

    // Whether the table grid of `in` equals, bit for bit, the table `owned` holds.
    bool same_grid(const AntennaTable& in, const PatternData& owned) noexcept {
      return owned.value.type == AntennaType::table && owned.field_h && owned.field_v &&
             same_bits(in.azimuth_rad, owned.azimuth_rad) &&
             same_bits(in.elevation_rad, owned.elevation_rad) &&
             same_bits(in.field_h, *owned.field_h) && same_bits(in.field_v, *owned.field_v);
    }

    // Only a table antenna's grid is checked and read: the table spans of any other type
    // are ignored, so they may be stale. A table grid equal to one of `shared` (the same
    // pattern of another configuration) shares its field storage; otherwise it gets new
    // storage, which nothing else holds.
    void own_pattern(const AntennaPattern& in,
                     PatternData& out,
                     std::span<const PatternData* const> shared) {
      out.value = antenna_fields(in);
      const bool table = in.type == AntennaType::table;
      const AntennaTable grid = table ? in.table : AntennaTable{};
      out.azimuth_rad = copy(grid.azimuth_rad);
      out.elevation_rad = copy(grid.elevation_rad);
      if (table)
        for (const PatternData* other : shared)
          if (other && same_grid(grid, *other)) {
            out.field_h = other->field_h;
            out.field_v = other->field_v;
            return;
          }
      out.field_h = std::make_shared<const std::vector<Complex>>(copy(grid.field_h));
      out.field_v = std::make_shared<const std::vector<Complex>>(copy(grid.field_v));
    }

    // +0.0 for -0.0, any other value as it is.
    double unsigned_zero(double value) noexcept { return value == 0 ? 0.0 : value; }

    // `in` with the defaults of sim::Waveform in every field its family does not read (the
    // pipeline tree carries only the family's fields; the chips are owned separately).
    Waveform family_only(const Waveform& in) noexcept {
      Waveform out;
      out.carrier_hz = in.carrier_hz;
      out.peak_power_w = in.peak_power_w;
      out.tx_loss = in.tx_loss;
      out.family = in.family;
      const auto chip_timing = [&] {
        out.chip_duration_s = in.chip_duration_s;
        out.support_origin_s = in.support_origin_s;
      };
      switch (in.family) {
        case WaveformFamily::lfm:
          out.duration_s = in.duration_s;
          out.bandwidth_hz = in.bandwidth_hz;
          break;
        case WaveformFamily::gaussian:
          out.sigma_s = in.sigma_s;
          out.support_sigma = in.support_sigma;
          break;
        case WaveformFamily::rectangular:
          out.duration_s = in.duration_s;
          out.support_origin_s = in.support_origin_s;
          break;
        case WaveformFamily::barker13:
        case WaveformFamily::phase_code:
          chip_timing();
          break;
        case WaveformFamily::barker:
          chip_timing();
          out.chip_count = in.chip_count;
          out.maximum_setup_bytes = in.maximum_setup_bytes;
          break;
        case WaveformFamily::polyphase:
          // The tree carries sequence_index for every code; the comparison ignores it for
          // codes other than zadoff_chu.
          chip_timing();
          out.code = in.code;
          out.chip_count = in.chip_count;
          out.sequence_index = in.sequence_index;
          out.maximum_setup_bytes = in.maximum_setup_bytes;
          break;
        case WaveformFamily::stepped_fm:
          out.sample_rate_hz = in.sample_rate_hz;
          out.num_steps = in.num_steps;
          out.step_duration_s = in.step_duration_s;
          out.frequency_step_hz = in.frequency_step_hz;
          out.start_frequency_hz = in.start_frequency_hz;
          out.frequency_offset_hz = in.frequency_offset_hz;
          out.maximum_setup_bytes = in.maximum_setup_bytes;
          break;
        case WaveformFamily::fmcw:
          break;
        case WaveformFamily::ideal_fd:
          out.pulse_energy_s = in.pulse_energy_s;
          break;
      }
      return out;
    }

    // Check `in` against the owned timing and waveform and resolve it: 0 becomes the
    // configured pulse count and code length; a family without chips, and Mode::fmcw (which
    // transmits no code), keep max_chips 0.
    void check_capacity(Checker& c,
                        const Capacity& in,
                        Mode mode,
                        const TimingData& timing,
                        const WaveformData& waveform,
                        Capacity& out) {
      const Timing& t = timing.value;
      const std::int64_t pulses_limit = kInt32Max - 1 - t.history_pulses;
      if (in.max_pulses != 0)
        c.count(in.max_pulses,
                t.pulses,
                pulses_limit,
                "capacity.max_pulses",
                "must be 0 or from timing.pulses to 2^31-2 - timing.history_pulses");
      out.max_pulses = in.max_pulses != 0 ? in.max_pulses : t.pulses;
      const std::int64_t length = mode == Mode::fmcw ? 0 : code_length(waveform);
      out.max_chips = 0;
      if (length == 0) return;
      const WaveformFamily family = waveform.value.family;
      const bool barker = family == WaveformFamily::barker || family == WaveformFamily::barker13;
      if (in.max_chips != 0)
        c.count(in.max_chips,
                length,
                barker ? 13 : kInt32Max,
                "capacity.max_chips",
                barker ? "must be 0 or from the code's length to 13 (the longest Barker code)"
                       : "must be 0 or from the code's length to 2^31-1");
      out.max_chips = in.max_chips != 0 ? in.max_chips : length;
    }

    // The capacity of `in` against the owned timing and waveform of `data`, resolved into
    // data.capacity, and the block size against the configured pulses: checked against the
    // first dwell only, since a later, shorter dwell runs blocks of at most its pulses.
    Status own_capacity(const SimulatorConfig& in, ConfigData& data, config::Error& error) {
      Checker check(error);
      check_capacity(check, in.capacity, in.mode, data.timing, data.waveform, data.capacity);
      check.require(in.advanced.pulses_per_block <= in.timing.pulses,
                    "advanced.pulses_per_block",
                    "exceeds timing.pulses");
      return check.status();
    }

    std::int64_t grow(std::int64_t current, std::int64_t need) noexcept {
      if (need <= current) return current;
      const std::int64_t doubled = current > kInt64Max / 2 ? kInt64Max : 2 * current;
      return std::max(need, doubled);
    }
    // Whether a receive element of `antenna` sits on one of its transmit antennas, compared on
    // the body-frame offsets as the pipeline rounds them (an approximation of the scene-frame
    // test synthesis makes; see check_combination).
    bool coincident(const AntennaData& antenna) {
      if (!antenna.has_array) return true;
      std::vector<Vec3> transmit = antenna.tx_offsets_body_m;
      if (transmit.empty()) transmit.push_back(antenna.tx_offset_body_m.value_or(Vec3{0, 0, 0}));
      for (const Vec3& receive : antenna.rx_offsets_body_m)
        for (const Vec3& source : transmit)
          if (static_cast<double>(static_cast<float>(receive[0])) == source[0] &&
              static_cast<double>(static_cast<float>(receive[1])) == source[1] &&
              static_cast<double>(static_cast<float>(receive[2])) == source[2])
            return true;
      return false;
    }

    bool zero(const Vec3& value) { return value[0] == 0 && value[1] == 0 && value[2] == 0; }

    // A platform that stands still for the whole dwell: no knots and no motion model (the
    // origin, identity attitude); a linear motion model with a zero velocity, a stationary
    // track, or a constant-velocity or constant-turn-rate track with zero speed and no turn
    // (its position, and its attitude or its heading as a yaw); or knots that all hold
    // one position and a zero velocity (given or derived), and, unless `any_attitude`, one
    // attitude. Its position and normalized attitude (the first knot's) go to `position` and
    // `attitude`.
    bool stationary(const ConfigData& config,
                    const PlatformData& platform,
                    Vec3& position,
                    Quat& attitude,
                    bool any_attitude = false) {
      const TrajectoryData& path = platform.trajectory;
      position = {0, 0, 0};
      attitude = {1, 0, 0, 0};
      if (platform.motion) {
        const MotionModel& model = config.motions[*platform.motion].value;
        position = model.position_m;
        if (model.kind == MotionKind::linear)
          return zero(model.velocity_m_s) &&
                 is_ok(scene::detail::knot_attitude(model.attitude.data(), attitude));
        // A stationary track, or a track with zero speed that does not turn, stays at its
        // position with its heading as a yaw.
        const bool still = model.kind == MotionKind::track &&
                           (model.track == TrackKind::stationary ||
                            (model.track == TrackKind::constant_velocity && model.speed_m_s == 0) ||
                            (model.track == TrackKind::constant_turn_rate && model.speed_m_s == 0 &&
                             model.turn_rate_rad_s == 0));
        if (!still) return false;
        attitude = scene::detail::rigid::about_axis(2, model.heading_rad);
        return true;
      }
      if (path.times_s.empty()) return true;
      position = path.position_m.front();
      for (const Vec3& row : path.position_m)
        if (row != position) return false;
      for (const Vec3& row : path.velocity_m_s)
        if (row[0] != 0 || row[1] != 0 || row[2] != 0) return false;
      if (path.attitude.empty()) return true;
      if (!any_attitude)
        for (const Quat& row : path.attitude)
          if (row != path.attitude.front()) return false;
      return is_ok(scene::detail::knot_attitude(path.attitude.front().data(), attitude));
    }

    // The transmit offsets of `antenna` (the body origin when none is given).
    std::vector<Vec3> transmit_offsets(const AntennaData& antenna) {
      std::vector<Vec3> offsets = antenna.tx_offsets_body_m;
      if (offsets.empty()) offsets.push_back(antenna.tx_offset_body_m.value_or(Vec3{0, 0, 0}));
      return offsets;
    }

    // Whether a receive phase center falls on a transmit one, with the transmitter at
    // `transmitter` under `transmit_attitude` and the receiver at `receiver` under
    // `receive_attitude`, as the schedule places them: the transmit centers at the
    // transmitter's position plus its rotated transmit offsets, each receive center at the
    // receiver's position plus its rotated receive offset as a float (the receiver's position
    // alone without an array).
    // The transmit and receive phase centers of `centers_meet`, as the schedule places them.
    void phase_centers(const AntennaData& antenna,
                       const Vec3& transmitter,
                       const Quat& transmit_attitude,
                       const Vec3& receiver,
                       const Quat& receive_attitude,
                       std::vector<Vec3>& sources,
                       std::vector<Vec3>& elements);

    bool centers_meet(const AntennaData& antenna,
                      const Vec3& transmitter,
                      const Quat& transmit_attitude,
                      const Vec3& receiver,
                      const Quat& receive_attitude) {
      std::vector<Vec3> sources, elements;
      phase_centers(antenna,
                    transmitter,
                    transmit_attitude,
                    receiver,
                    receive_attitude,
                    sources,
                    elements);
      for (const Vec3& element : elements)
        for (const Vec3& source : sources)
          if (element == source) return true;
      return false;
    }

    void phase_centers(const AntennaData& antenna,
                       const Vec3& transmitter,
                       const Quat& transmit_attitude,
                       const Vec3& receiver,
                       const Quat& receive_attitude,
                       std::vector<Vec3>& sources,
                       std::vector<Vec3>& elements) {
      sources.clear();
      elements.clear();
      for (const Vec3& offset : transmit_offsets(antenna)) {
        const Vec3 turned = radio::rotate_array_offset(transmit_attitude.data(), offset.data());
        sources.push_back(
            {transmitter[0] + turned[0], transmitter[1] + turned[1], transmitter[2] + turned[2]});
      }
      if (!antenna.has_array) elements.push_back(receiver);
      for (const Vec3& offset : antenna.rx_offsets_body_m) {
        const Vec3 turned = radio::rotate_array_offset(receive_attitude.data(), offset.data());
        elements.push_back({receiver[0] + static_cast<double>(static_cast<float>(turned[0])),
                            receiver[1] + static_cast<double>(static_cast<float>(turned[1])),
                            receiver[2] + static_cast<double>(static_cast<float>(turned[2]))});
      }
    }

    // Time and frequency-independent targets: a trajectory target whose knots all hold one
    // position with zero velocity (given or derived), or a plain target with zero velocity and
    // no body. The first of them (its typed path) that stands exactly on one of the phase
    // centers `centers`, or empty.
    std::string static_target_on(const TargetsData& targets, const std::vector<Vec3>& centers) {
      const auto on = [&](const Vec3& position) {
        return std::find(centers.begin(), centers.end(), position) != centers.end();
      };
      for (std::size_t i = 0; i < targets.targets.size(); ++i) {
        const TargetData& target = targets.targets[i];
        if (target.position_m.empty()) continue;
        const Vec3 first = target.position_m.front();
        const bool still =
            std::all_of(target.position_m.begin(),
                        target.position_m.end(),
                        [&](const Vec3& row) { return row == first; }) &&
            std::all_of(target.velocity_m_s.begin(), target.velocity_m_s.end(), zero);
        if (still && on(first)) return "targets.targets[" + std::to_string(i) + "]";
      }
      for (std::size_t i = 0; i < targets.plain.size(); ++i) {
        const PlainTarget& target = targets.plain[i];
        if (!target.body && zero(target.velocity_m_s) && on(target.position_m))
          return "targets.plain[" + std::to_string(i) + "]";
      }
      return {};
    }

    // Whether a receive offset, rounded to single precision as the pipeline rounds it, equals a
    // transmit offset (the body origin when none is given).
    bool offsets_coincide(const AntennaData& antenna) {
      for (const Vec3& receive : antenna.rx_offsets_body_m)
        for (const Vec3& source : transmit_offsets(antenna))
          if (static_cast<double>(static_cast<float>(receive[0])) == source[0] &&
              static_cast<double>(static_cast<float>(receive[1])) == source[1] &&
              static_cast<double>(static_cast<float>(receive[2])) == source[2])
            return true;
      return false;
    }

    // Whether motion models `a` and `b` of `config` give the same pose at every instant: the
    // same model, or two linear or two track models with equal values and references.
    bool same_motion(const ConfigData& config, std::size_t a, std::size_t b) {
      if (a == b) return true;
      const MotionModel &x = config.motions[a].value, &y = config.motions[b].value;
      if (x.kind != y.kind || x.reference.has_value() != y.reference.has_value() ||
          (x.reference && x.reference->gps_ns != y.reference->gps_ns))
        return false;
      if (x.kind == MotionKind::linear)
        return x.position_m == y.position_m && x.velocity_m_s == y.velocity_m_s &&
               x.attitude == y.attitude;
      if (x.kind == MotionKind::track)
        return x.track == y.track && x.position_m == y.position_m &&
               x.heading_rad == y.heading_rad && x.speed_m_s == y.speed_m_s &&
               x.turn_rate_rad_s == y.turn_rate_rad_s &&
               x.lateral_amplitude_m == y.lateral_amplitude_m && x.wavelength_m == y.wavelength_m &&
               x.phase_rad == y.phase_rad;
      return false;
    }

    // Whether a receive phase center falls on a transmit one in a bistatic geometry (the
    // receiver `receiver_platform`) in one of two cases the rule foresees:
    // - both platforms stand still (the attitudes are ignored on a side whose offsets are all
    //   zero, where they cannot move a phase center);
    // - both platforms move on the same trajectory (equal reference, knot times, positions,
    //   velocities and attitudes): the centers are compared at each knot under its attitude,
    //   and always meet when every offset is zero.
    // - both platforms move by the same motion model, or by two linear or track models with
    //   equal values (same_motion): they share every pose, so the centers meet when every
    //   offset is zero or a receive offset is a transmit offset (offsets_coincide).
    // Other moving platforms whose centers meet at a pulse are not foreseen.
    bool coincident_bistatic(const ConfigData& config, const PlatformData& receiver_platform) {
      const AntennaData& antenna = config.antenna;
      const std::vector<Vec3> offsets = transmit_offsets(antenna);
      const bool transmit_zero = std::all_of(offsets.begin(), offsets.end(), zero);
      const bool receive_zero =
          std::all_of(antenna.rx_offsets_body_m.begin(), antenna.rx_offsets_body_m.end(), zero);
      Vec3 transmitter{}, receiver{};
      Quat transmit_attitude{}, receive_attitude{};
      if (stationary(config, config.platform, transmitter, transmit_attitude, transmit_zero) &&
          stationary(config, receiver_platform, receiver, receive_attitude, receive_zero))
        return centers_meet(antenna, transmitter, transmit_attitude, receiver, receive_attitude);
      // Both platforms on one motion model, or on two linear or track models with equal values:
      // they share every pose, so a receive phase center meets a transmit one when every offset
      // is zero, or when a receive offset (rounded as the pipeline rounds it) is a transmit
      // offset, whatever the attitude.
      if (config.platform.motion && receiver_platform.motion &&
          same_motion(config, *config.platform.motion, *receiver_platform.motion))
        return (transmit_zero && receive_zero) || offsets_coincide(antenna);
      const TrajectoryData &a = config.platform.trajectory, &b = receiver_platform.trajectory;
      if (a.times_s.empty() || a.reference.gps_ns != b.reference.gps_ns || a.times_s != b.times_s ||
          a.position_m != b.position_m || a.velocity_m_s != b.velocity_m_s ||
          a.attitude != b.attitude)
        return false;
      if (transmit_zero && receive_zero) return true;
      for (std::size_t k = 0; k < a.times_s.size(); ++k) {
        Quat attitude{1, 0, 0, 0};
        if (!a.attitude.empty() &&
            !is_ok(scene::detail::knot_attitude(a.attitude[k].data(), attitude)))
          return false;
        if (centers_meet(antenna, a.position_m[k], attitude, a.position_m[k], attitude))
          return true;
      }
      return false;
    }

    // The bistatic geometry: what the scenario refuses for it (a mode other than pd, a
    // polarized antenna, STC, content other than point targets) and what the scatter stage
    // refuses (a table antenna, and an analytic pattern whose mounting, steered by its side's
    // beam, pitches or rolls it, which makes it polarized).
    void bistatic_rules(Checker& c, const ConfigData& config) {
      if (config.mode != Mode::pulse_doppler)
        c.fail("mode",
               "the bistatic geometry (a transmitter and a receiver platform) supports "
               "Mode::pulse_doppler only",
               StatusCode::not_supported);
      struct Side {
        const PatternData& pattern;
        const Beam& beam;
        const char* type;
        const char* mounting;
        const char* elevation;
      };
      for (const Side& side : {Side{config.antenna.transmit,
                                    config.transmit_beam,
                                    "antenna.transmit.type",
                                    "antenna.transmit.pattern_to_body",
                                    "beam.transmit.elevation_rad"},
                               Side{config.antenna.receive,
                                    config.receive_beam,
                                    "antenna.receive.type",
                                    "antenna.receive.pattern_to_body",
                                    "beam.receive.elevation_rad"}}) {
        const AntennaPattern& p = side.pattern.value;
        if (p.type == AntennaType::polarized || p.type == AntennaType::table)
          c.fail(side.type,
                 "the bistatic geometry supports scalar antennas only (isotropic or analytic), "
                 "not a polarized or table antenna",
                 StatusCode::not_supported);
        else if (p.type == AntennaType::analytic && tilted(p.pattern_to_body))
          c.fail(side.mounting,
                 "the bistatic geometry refuses an analytic pattern whose mounting pitches or "
                 "rolls it (x or y nonzero): that makes the pattern polarized",
                 StatusCode::not_supported);
        else if (p.type == AntennaType::analytic && tilted(steered(p.pattern_to_body, side.beam)))
          c.fail(side.elevation,
                 "the bistatic geometry refuses a beam that pitches or rolls an analytic "
                 "pattern (an elevation steer): that makes the pattern polarized",
                 StatusCode::not_supported);
      }
      if (config.receiver.value.stc)
        c.fail("receiver.stc",
               "STC is not supported in the bistatic geometry",
               StatusCode::not_supported);
      if (const char* content = bistatic_content_refusal(config))
        c.fail(content,
               "this scene content does not support the bistatic geometry",
               StatusCode::not_supported);
    }

    // Pulse-Doppler and SAR: the scenario's rules for SAR (one phase center, and no history
    // pulses, mode pd only), and the timeline's rules for staggered PRI, jitter and history.
    void pulse_rules(Checker& c, const ConfigData& config) {
      const Timing& timing = config.timing.value;
      const std::vector<double>& pattern = config.timing.pri_pattern_s;
      if (config.mode == Mode::sar) {
        if (config.antenna.has_array)
          c.fail("antenna.array", "mode sar images from a single phase center");
        c.require(timing.history_pulses == 0,
                  "timing.history_pulses",
                  "history pulses apply to Mode::pulse_doppler only");
      }
      if (!pattern.empty() && timing.history_pulses > 0)
        c.fail("timing.pri_pattern_s",
               "timing.pri_pattern_s with timing.history_pulses above 0 is not supported",
               StatusCode::not_supported);
      // Each block reads exactly history_pulses earlier transmissions; jitter would move a
      // fill pulse across the look-back edge.
      if (timing.jitter_bound_s > 0 && timing.history_pulses > 0)
        c.fail("timing.jitter_bound_s",
               "timing.jitter_bound_s above 0 with timing.history_pulses above 0 is not "
               "supported",
               StatusCode::not_supported);
      double shortest = pattern.empty() ? 1 / timing.prf_hz : pattern[0];
      for (const double pri : pattern) shortest = std::min(shortest, pri);
      c.require(timing.jitter_bound_s == 0 || timing.jitter_bound_s < shortest / 2,
                "timing.jitter_bound_s",
                "must be below half of every PRI");
    }

    // SAR in the frequency domain: the frequency axis the timeline requires (a first frequency
    // above 0 and a finite last one, computed as the scenario computes axis0), what the
    // receive effects and synthesis refuse in this domain, and a platform that moves by a
    // motion model the frequency domain cannot compute its Doppler for (the scenario refuses a
    // platform's kinematics there).
    void frequency_rules(Checker& c, const ConfigData& config) {
      const Timing& timing = config.timing.value;
      const double step_hz = config.sar.frequency_step_hz;
      const double half_span_hz = static_cast<double>(timing.samples - 1) / 2 * step_hz;
      const double first_hz = config.waveform.value.carrier_hz - half_span_hz;
      c.require(first_hz > 0 &&
                    std::isfinite(first_hz + static_cast<double>(timing.samples - 1) * step_hz),
                "sar.frequency_step_hz",
                "gives a first frequency waveform.carrier_hz - (timing.samples - 1) / 2 x "
                "frequency_step_hz at or below 0, or a last frequency that is not finite");
      const Receiver& r = config.receiver.value;
      const auto refuse = [&](bool present, const char* path) {
        if (present)
          c.fail(path,
                 "this receive effect does not take the frequency domain's samples",
                 StatusCode::not_supported);
      };
      refuse(r.gate_s.has_value(), "receiver.gate_s");
      refuse(r.stc.has_value(), "receiver.stc");
      refuse(r.filter.has_value(), "receiver.filter");
      refuse(r.iq.has_value(), "receiver.iq");
      refuse(r.dc_sqrt_w.has_value(), "receiver.dc_sqrt_w");
      refuse(r.adc.has_value(), "receiver.adc");
      refuse(!config.receiver.blanks_s.empty(), "receiver.blanks_s");
      if (r.noise && r.noise->mode == NoiseMode::hardware && r.noise->bandwidth_hz)
        c.fail("receiver.noise.bandwidth_hz",
               "frequency-domain hardware noise takes its bandwidth from the signal (samples / "
               "pulse energy)");
      const Synthesis& synthesis = config.advanced.synthesis;
      c.require(synthesis.delay_sampling == DelaySampling::automatic,
                "advanced.synthesis.delay_sampling",
                "the frequency domain takes no delay_sampling");
      c.require(synthesis.motion == PulseMotion::stop_and_hop,
                "advanced.synthesis.motion",
                "the frequency domain synthesizes stop-and-hop only");
      if (config.platform.motion &&
          config.motions[*config.platform.motion].value.kind != MotionKind::linear)
        c.fail(at(std::string("platforms"), config.platform.index).str() + ".motion",
               "the frequency domain computes each pulse's Doppler from knots or a linear "
               "motion model only",
               StatusCode::not_supported);
      // The host certification of a frequency-domain dwell (check_fd_geometry, the meshes'
      // delay support) cannot evaluate a seakeeping response, and a pose the pipeline then
      // refuses while it runs would break the Simulator.
      for (std::size_t i = 0; i < config.motions.size() && c.ok(); ++i)
        if (config.motions[i].value.kind == MotionKind::seakeeping)
          c.fail(at(std::string("motions"), i).str() + ".kind",
                 "the frequency domain cannot certify a seakeeping model's poses on the host: "
                 "ship motion runs in pulse-Doppler and in SAR's time domain",
                 StatusCode::not_supported);
    }

    // FMCW: the ramp schedule against the timing, as the dechirped timeline resolves it (the
    // common cases named by their field, then radio::prepare_fmcw_schedule), the transmit
    // sequence against the pulses and the array's transmit
    // antennas, history limits across and within ramps, and what the dechirped chain
    // refuses (STC, a delay sampling other than automatic).
    void ramp_rules(Checker& c, const ConfigData& config) {
      const Timing& timing = config.timing.value;
      const Ramp& ramp = config.ramp.value;
      radio::FmcwChirp chirp{};
      if (!c.require(is_ok(fmcw_chirp(config.ramp, chirp)), "ramp", "is not a valid ramp law"))
        return;
      const bool triangle = ramp.sweep == Sweep::triangle;
      if (!triangle)
        c.require(1 / timing.prf_hz >= chirp.ramp_duration_s,
                  "timing.prf_hz",
                  "gives a ramp interval 1 / prf_hz shorter than ramp.duration_s");
      else {
        c.require(timing.pulses % 2 == 0,
                  "timing.pulses",
                  "must be even with Sweep::triangle (up/down pairs)");
        require_grid(c,
                     "timing.prf_hz",
                     "a ramp interval 1 / prf_hz",
                     "prf_hz",
                     true,
                     1 / timing.prf_hz,
                     ramp.author_sample_rate_hz);
        c.require(std::nearbyint(2 / timing.prf_hz * ramp.author_sample_rate_hz) >=
                      2 * static_cast<double>(chirp.ramp_samples),
                  "timing.prf_hz",
                  "gives a triangle pair interval 2 / prf_hz shorter than its two ramps on the "
                  "authoring grid (prf_hz is the ramp rate: at most 1 / ramp.duration_s)");
      }
      radio::FmcwSchedule schedule{};
      double last_s = 0;
      if (c.ok())
        c.require(is_ok(fmcw_schedule(config.ramp, config.timing, schedule)) &&
                      is_ok(radio::fmcw_ramp_start(schedule, timing.pulses - 1, last_s)),
                  "timing",
                  "the dechirped timeline refuses the ramp schedule: its ramp starts are not "
                  "distinguishable or not representable");
      // Every ADC sample lies within its ramp, as the dechirped timeline requires: the last at
      // sample_delay_s + (samples - 1) / sample_rate_hz, below the ramp's duration.
      if (c.ok()) {
        const double step_s = 1 / timing.sample_rate_hz;
        const auto last = static_cast<double>(static_cast<std::int32_t>(timing.samples) - 1);
        c.require(timing.sample_delay_s + last * step_s < chirp.ramp_duration_s,
                  "timing.samples",
                  "the last ADC sample, sample_delay_s + (samples - 1) / sample_rate_hz, must "
                  "come before the ramp ends (ramp.duration_s)");
      }
      // TDM-MIMO: the antennas the sequence names exist and are all named, and the dwell ends
      // on a whole repetition.
      const std::vector<std::int64_t>& sequence = config.ramp.tx_sequence;
      const std::size_t antennas =
          std::max<std::size_t>(config.antenna.tx_offsets_body_m.size(), 1);
      std::vector<bool> named(antennas, false);
      if (sequence.empty()) named[0] = true;
      const std::string sequence_path = "ramp.tx_sequence";
      for (std::size_t i = 0; i < sequence.size(); ++i) {
        const auto antenna = static_cast<std::size_t>(sequence[i]);
        if (c.require(antenna < antennas,
                      at(sequence_path, i),
                      "names a transmit antenna the array does not have "
                      "(antenna.array.tx_offsets_body_m)"))
          named[antenna] = true;
      }
      if (!sequence.empty())
        c.require(timing.pulses % static_cast<std::int64_t>(sequence.size()) == 0,
                  sequence_path,
                  "must divide timing.pulses: a dwell ends on a whole repetition");
      c.require(config.ramp.ddm() || std::find(named.begin(), named.end(), false) == named.end(),
                "antenna.array.tx_offsets_body_m",
                "holds a transmit antenna that ramp.tx_sequence never names");
      if (config.ramp.ddm() && c.ok()) {
        c.require(sequence.empty(), sequence_path, "is mutually exclusive with DDM");
        const std::span<const double> phases =
            config.ramp.ddm_phase_codes_rad
                ? std::span<const double>(*config.ramp.ddm_phase_codes_rad)
                : std::span<const double>{};
        const Status code = scene::detail::validate_ddm_code(
            {config.ramp.ddm_doppler_offsets, config.ramp.ddm_initial_phase_rad, phases},
            static_cast<std::int32_t>(antennas),
            static_cast<std::int32_t>(timing.pulses),
            ramp.sweep == Sweep::triangle);
        c.require(is_ok(code), "ramp.ddm", code.message);
        const std::int64_t limit =
            scene::detail::ddm_block_windows(static_cast<std::int64_t>(antennas),
                                             timing.pulses,
                                             ramp.history_ramps,
                                             kMaximumBlockWindows,
                                             !config.meshes.empty());
        if (c.require(limit > 0,
                      "ramp.history_ramps",
                      "DDM history exceeds the TX row budget for one ramp"))
          c.require(std::min(config.advanced.pulses_per_block, timing.pulses) <= limit,
                    "advanced.pulses_per_block",
                    "exceeds the DDM TX row budget");
      }
      // History ramps: every ramp's samples inside its own ramp period, as the timeline
      // requires of a look-back.
      if (ramp.history_ramps > 0) {
        const double step_s = 1 / timing.sample_rate_hz;
        // The timeline multiplies its int32 sample count by the step.
        const auto count = static_cast<double>(static_cast<std::int32_t>(timing.samples));
        // check_ramp_timing has refused a negative sample delay.
        bool inside = true;
        double start_s = 0, next_s = 0;
        for (std::int64_t i = 0; i < timing.pulses && inside && c.ok(); ++i) {
          inside = is_ok(radio::fmcw_ramp_start(schedule, i, start_s));
          if (i + 1 < timing.pulses)
            inside = inside && is_ok(radio::fmcw_ramp_start(schedule, i + 1, next_s));
          else
            next_s =
                start_s + (schedule.spec.pairs ? schedule.spec.ramp_duration_s : schedule.period_s);
          const double end_s = start_s + timing.sample_delay_s + count * step_s;
          inside = inside && std::isfinite(end_s) && end_s <= next_s;
        }
        if (c.ok())
          c.require(inside,
                    "timing.sample_delay_s",
                    "with ramp.history_ramps above 0 every ramp's samples must end by the next "
                    "ramp's start");
      }
      if (config.receiver.value.stc)
        c.fail("receiver.stc",
               "STC needs fast time: Mode::fmcw samples beat frequencies, not echo delays",
               StatusCode::not_supported);
      c.require(config.advanced.synthesis.delay_sampling == DelaySampling::automatic,
                "advanced.synthesis",
                "Mode::fmcw synthesis takes no delay_sampling");
    }

    // The transmit times of a dwell, seconds after its start, as its timeline generates them:
    // the history fills and the pulses at fixed PRF, the staggered running sums, the explicit
    // times, or the FMCW ramp starts. False with jitter, whose times are drawn.
    bool transmit_times(const ConfigData& config, std::vector<double>& out) {
      const Timing& t = config.timing.value;
      out.clear();
      if (config.mode == Mode::fmcw) {
        radio::FmcwSchedule schedule{};
        if (!is_ok(fmcw_schedule(config.ramp, config.timing, schedule))) return true;
        for (std::int64_t i = 0; i < t.pulses; ++i) {
          double start_s = 0;
          if (is_ok(radio::fmcw_ramp_start(schedule, i, start_s))) out.push_back(start_s);
        }
        return true;
      }
      if (t.jitter_bound_s != 0) return false;
      if (!config.timing.pulse_times_s.empty()) {
        out = config.timing.pulse_times_s;
        return true;
      }
      const std::vector<double>& pattern = config.timing.pri_pattern_s;
      if (!pattern.empty()) {
        double nominal = 0;
        for (std::int64_t i = 0; i < t.pulses; ++i) {
          out.push_back(nominal);
          nominal = nominal + pattern[static_cast<std::size_t>(i) % pattern.size()];
        }
        return true;
      }
      const double pri_s = 1 / t.prf_hz;
      const std::int64_t fills = t.history_pulses > 0 ? t.history_pulses + 1 : 0;
      for (std::int64_t i = -fills; i < t.pulses; ++i)
        out.push_back(0.0 + static_cast<double>(i) * pri_s);
      return true;
    }

    // The attitude of knots `path` at `offset_s` after `epoch`, as the sampled platform
    // interpolates it: the knot's attitude exactly at a knot, otherwise the slerp of the
    // interval's two attitudes at the located fraction (the arithmetic of sampled_attitude in
    // the sampled platform model). False outside the knots or without attitudes.
    bool knot_slerp(const TrajectoryData& path, Epoch epoch, double offset_s, Quat& out) {
      if (path.attitude.size() != path.times_s.size() || path.times_s.empty()) return false;
      scene::detail::KnotLocation at{};
      if (!is_ok(scene::detail::locate_knot(path.reference,
                                            path.times_s.data(),
                                            path.times_s.size(),
                                            epoch,
                                            offset_s,
                                            at)))
        return false;
      Quat start{}, end{};
      if (!is_ok(scene::detail::knot_attitude(path.attitude[at.left].data(), start))) return false;
      if (at.exact) {
        out = start;
        return true;
      }
      if (!is_ok(scene::detail::knot_attitude(path.attitude[at.left + 1].data(), end)))
        return false;
      const double fraction = at.fraction;
      double start_norm_squared = 0, end_norm_squared = 0;
      for (std::size_t j = 0; j < 4; ++j) {
        start_norm_squared += start[j] * start[j];
        end_norm_squared += end[j] * end[j];
      }
      const double start_norm = std::sqrt(start_norm_squared);
      const double end_norm = std::sqrt(end_norm_squared);
      double dot = 0;
      for (std::size_t j = 0; j < 4; ++j) {
        start[j] /= start_norm;
        end[j] /= end_norm;
        dot += start[j] * end[j];
      }
      if (dot < 0)
        for (double& component : end) component = -component;
      double difference_squared = 0, sum_squared = 0;
      for (std::size_t j = 0; j < 4; ++j) {
        difference_squared += (end[j] - start[j]) * (end[j] - start[j]);
        sum_squared += (end[j] + start[j]) * (end[j] + start[j]);
      }
      const double angle = 2 * std::atan2(std::sqrt(difference_squared), std::sqrt(sum_squared));
      const auto weight = [angle](double share) {
        return angle < 1e-4 ? share * (1 + (1 - share * share) * angle * angle / 6)
                            : std::sin(share * angle) / std::sin(angle);
      };
      const double start_weight = weight(1 - fraction), end_weight = weight(fraction);
      double norm = 0;
      for (std::size_t j = 0; j < 4; ++j) {
        out[j] = start_weight * start[j] + end_weight * end[j];
        norm += out[j] * out[j];
      }
      norm = std::sqrt(norm);
      if (!std::isfinite(norm) || norm <= 0) return false;
      for (double& component : out) component /= norm;
      return true;
    }

  }  // namespace

  bool receiver_hardware_available() noexcept {
#if defined(CURF_SIMULATOR_RECEIVER_HW)
    return true;
#else
    return false;
#endif
  }

  Status own_timing(const Timing& in,
                    Mode mode,
                    SampleDomain domain,
                    TimingData& out,
                    config::Error& error) noexcept {
    return guarded(error, [&] {
      Checker check(error);
      check_timing(check, in, mode, domain);
      if (!check.ok()) return check.status();
      TimingData data;
      data.value = in;
      // FMCW window indices are ramp IDs, at least 1: the scenario's FMCW default is 1.
      if (mode == Mode::fmcw && data.value.first_window == 0) data.value.first_window = 1;
      data.transmission_ids = copy(in.transmission_ids);
      data.pri_pattern_s = copy(in.pri_pattern_s);
      data.pulse_times_s = copy(in.pulse_times_s);
      data.value.transmission_ids = {};
      data.value.pri_pattern_s = {};
      data.value.pulse_times_s = {};
      // A zero bound is not written into the tree, whatever its sign. jitter_seed stays: the
      // tree carries it even without jitter, so the comparison ignores it there instead.
      data.value.jitter_bound_s = unsigned_zero(in.jitter_bound_s);
      out = std::move(data);
      return success();
    });
  }

  Status own_waveform(const Waveform& in,
                      Mode mode,
                      SampleDomain domain,
                      WaveformData& out,
                      config::Error& error) noexcept {
    return guarded(error, [&] {
      Checker check(error);
      check_waveform(check, in, mode, domain);
      if (!check.ok()) return check.status();
      WaveformData data;
      // FMCW reads the transmitter only and keeps the value as given (its timeline takes no
      // parameter change: every waveform change rebuilds).
      data.value = mode == Mode::fmcw ? in : family_only(in);
      if (mode != Mode::fmcw && in.family == WaveformFamily::phase_code)
        data.chips = copy(in.chips);
      data.value.chips = {};
      out = std::move(data);
      return success();
    });
  }

  Status own_antenna(const Antenna& in,
                     AntennaData& out,
                     config::Error& error,
                     std::span<const AntennaData* const> shared) noexcept {
    return guarded(error, [&] {
      Checker check(error);
      check_antenna(check, in);
      if (!check.ok()) return check.status();
      std::vector<const PatternData*> transmit, receive;
      for (const AntennaData* other : shared) {
        transmit.push_back(other ? &other->transmit : nullptr);
        receive.push_back(other ? &other->receive : nullptr);
      }
      AntennaData data;
      own_pattern(in.transmit, data.transmit, transmit);
      own_pattern(in.receive, data.receive, receive);
      data.has_array = in.array.has_value();
      if (in.array) {
        data.rx_offsets_body_m = copy(in.array->rx_offsets_body_m);
        data.tx_offset_body_m = in.array->tx_offset_body_m;
        data.tx_offsets_body_m = copy(in.array->tx_offsets_body_m);
      }
      data.nominal_rx_jones = in.nominal_rx_jones;
      out = std::move(data);
      return success();
    });
  }

  Status own_receiver(const Receiver& in, ReceiverData& out, config::Error& error) noexcept {
    return guarded(error, [&] {
      Checker check(error);
      check_receiver(check, in);
      if (!check.ok()) return check.status();
      ReceiverData data;
      data.value = in;
      // The noise and phase-error fields of the modes not selected take their defaults. Every
      // other effect's fields are read (a filter's ripple_db too: the filter model refuses it
      // outside chebyshev1, so it is kept for that refusal).
      if (in.noise) {
        const Noise defaults;
        Noise& noise = *data.value.noise;
        if (noise.mode != NoiseMode::hardware) {
          noise.temperature_k = defaults.temperature_k;
          noise.noise_factor = defaults.noise_factor;
          noise.bandwidth_hz = defaults.bandwidth_hz;
        }
        if (noise.mode != NoiseMode::rms) noise.rms_sqrt_w = defaults.rms_sqrt_w;
      }
      if (in.phase_error) {
        const PhaseError defaults;
        PhaseError& phase = *data.value.phase_error;
        if (phase.mode == PhaseErrorMode::table) {
          data.phase_rad = copy(in.phase_error->phase_rad);
          data.source_id = in.phase_error->source_id;
          phase.quadratic_rad = defaults.quadratic_rad;
          phase.cubic_rad = defaults.cubic_rad;
        }
        phase.phase_rad = {};
        phase.source_id = {};
      }
      if (in.correction) {
        data.correction_id = in.correction->id;
        data.value.correction->id = {};
      }
      data.blanks_s = copy(in.blanks_s);
      data.value.blanks_s = {};
      out = std::move(data);
      return success();
    });
  }

  Status own_beam(const Beam& in, Beam& out, config::Error& error) noexcept {
    return own_beam(in, "beam.", out, error);
  }

  Status own_beam(const Beam& in, const char* path, Beam& out, config::Error& error) noexcept {
    return guarded(error, [&] {
      Checker check(error);
      const std::string p = path;
      check.finite(in.azimuth_rad, p + "azimuth_rad");
      check.finite(in.elevation_rad, p + "elevation_rad");
      // A zero angle adds no rotation, whatever its sign.
      if (check.ok()) out = {unsigned_zero(in.azimuth_rad), unsigned_zero(in.elevation_rad)};
      return check.status();
    });
  }

  const char* trajectory_path(std::size_t index) noexcept {
    return index == 0 ? "platforms[0].trajectory." : "platforms[1].trajectory.";
  }

  const char* coverage_path(std::size_t index) noexcept {
    return index == 0 ? "platforms[0].trajectory.times" : "platforms[1].trajectory.times";
  }

  Status own_trajectory(const PlatformTrajectory& in,
                        const char* path,
                        TrajectoryData& out,
                        config::Error& error) noexcept {
    return guarded(error, [&] {
      Checker check(error);
      check_trajectory(check, in, path);
      if (!check.ok()) return check.status();
      TrajectoryData data;
      data.reference = in.times.reference;
      data.times_s = copy(in.times.times_s);
      data.position_m = copy(in.position_m);
      data.velocity_m_s = copy(in.velocity_m_s);
      data.attitude = copy(in.attitude);
      out = std::move(data);
      return success();
    });
  }

  Status own_targets(const TargetUpdate& in,
                     std::size_t motions,
                     TargetsData& out,
                     config::Error& error) noexcept {
    return guarded(error, [&] {
      Checker check(error);
      check_targets(check, in, motions);
      if (!check.ok()) return check.status();
      TargetsData data;
      data.reference = in.times.reference;
      data.times_s = copy(in.times.times_s);
      data.targets.reserve(in.targets.size());
      for (const TargetTrajectory& target : in.targets) {
        TargetData& row = data.targets.emplace_back();
        row.value = target;
        row.position_m = copy(target.position_m);
        row.velocity_m_s = copy(target.velocity_m_s);
        row.value.position_m = {};
        row.value.velocity_m_s = {};
      }
      data.plain = copy(in.plain);
      out = std::move(data);
      return success();
    });
  }

  namespace {
    // The sea, the meshes, their scene, the sea's hulls and the terrain objects' use, once the
    // parts they index are owned, then the wakes over the sea and their vessels' meshes. A wake
    // vessel in a build without the complex scene is refused before the meshes are, at the wakes'
    // own field.
    Status own_sea_and_meshes(const SimulatorConfig& in,
                              ConfigData& data,
                              config::Error& error) noexcept {
      if (in.sea) {
        const Status status = own_sea(*in.sea, in.waveform.carrier_hz, data.sea.emplace(), error);
        if (!is_ok(status)) return status;
      }
      if (in.sea && in.wakes && !in.wakes->vessels.empty() && !complex_scene_available()) {
        std::snprintf(error.path, sizeof(error.path), "%s", "wakes.vessels");
        std::snprintf(error.message,
                      sizeof(error.message),
                      "%s",
                      "a wake vessel is a mesh, which needs the complex scene, which this build "
                      "lacks (it was built without the OptiX headers)");
        return unsupported("the Simulator does not support this request");
      }
      Status status = own_meshes(in, data, error);
      if (!is_ok(status)) return status;
      status = own_wakes(in, data, error);
      if (!is_ok(status)) return status;
      return own_seakeeping(in, data, error);
    }
  }  // namespace

  Status own_config(const SimulatorConfig& in, ConfigData& out, config::Error& error) noexcept {
    return guarded(error, [&] {
      ConfigData data;
      Checker check(error);
      check_mode(check, in.mode, in.domain);
      if (!check.ok()) return check.status();
      check_advanced(check, in.advanced);
      if (!check.ok()) return check.status();
      check.count(in.scene.max_targets, 0, kInt64Max, "scene.max_targets", "must be >= 0");
      check.count(in.scene.max_knots, 0, kInt64Max, "scene.max_knots", "must be >= 0");
      check.count(in.scene.rcs_seed, 0, kInt64Max, "scene.rcs_seed", "must be at least 0");
      check.count(in.epoch.gps_ns, 0, kInt64Max, "epoch", "must be at least 0");
      // The roles: none or one monostatic platform, or one transmitter and one receiver.
      const std::size_t count = in.platforms.size();
      std::size_t transmitter = 0, receiver = 0, transmitters = 0;
      if (count > 2)
        check.fail("platforms",
                   "at most two platforms: one transmitter and one receiver (several receivers "
                   "are not supported)",
                   StatusCode::not_supported);
      for (std::size_t i = 0; i < count && check.ok(); ++i) {
        const std::string p = at(std::string("platforms"), i).str();
        check.count(in.platforms[i].entity_id,
                    1,
                    kInt64Max,
                    p + ".entity_id",
                    "must be at least 1");
        const PlatformRole role = in.platforms[i].role;
        if (role > PlatformRole::receiver)
          check.fail(p + ".role", "is not a platform role");
        else if (count == 1)
          check.require(role == PlatformRole::monostatic,
                        p + ".role",
                        "one platform is monostatic: a transmitter needs a receiver platform and "
                        "a receiver a transmitter platform");
        else if (role == PlatformRole::monostatic)
          check.fail(p + ".role", "two platforms take the roles transmitter and receiver");
        else if (role == PlatformRole::transmitter) {
          transmitter = i;
          ++transmitters;
        } else
          receiver = i;
      }
      if (count == 2 && check.ok()) bistatic_pair(check, in, transmitters);
      if (!check.ok()) return check.status();
      if (in.mode == Mode::fmcw) {
        check_ramp(check, in.ramp);
        if (check.ok()) {
          data.ramp.value = in.ramp;
          data.ramp.tx_sequence = copy(in.ramp.tx_sequence);
          data.ramp.value.tx_sequence = {};
          data.ramp.ddm_doppler_offsets = copy(in.ramp.ddm_doppler_offsets);
          data.ramp.ddm_initial_phase_rad = copy(in.ramp.ddm_initial_phase_rad);
          if (!in.ramp.ddm_phase_codes_rad.empty())
            data.ramp.ddm_phase_codes_rad =
                std::make_shared<const std::vector<double>>(copy(in.ramp.ddm_phase_codes_rad));
          data.ramp.value.ddm_doppler_offsets = {};
          data.ramp.value.ddm_initial_phase_rad = {};
          data.ramp.value.ddm_phase_codes_rad = {};
        }
      }
      if (check.ok()) check_motions(check, in.motions);
      platform_motions(check, in);
      if (!check.ok()) return check.status();
      data.motions.reserve(in.motions.size());
      for (const MotionModel& model : in.motions) {
        MotionData& motion = data.motions.emplace_back();
        motion.value = model;
        const std::span<const Sinusoid> lists[] =
            {model.surge, model.sway, model.heave, model.roll, model.pitch, model.yaw};
        for (std::size_t component = 0; component < 6; ++component)
          if (model.kind == MotionKind::oscillation)
            motion.terms[component] = copy(lists[component]);
        motion.value.surge = motion.value.sway = motion.value.heave = {};
        motion.value.roll = motion.value.pitch = motion.value.yaw = {};
        if (model.kind == MotionKind::sampled) {
          TrajectoryData& path = motion.trajectory;
          path.reference = model.trajectory.times.reference;
          path.times_s = copy(model.trajectory.times.times_s);
          path.position_m = copy(model.trajectory.position_m);
          path.velocity_m_s = copy(model.trajectory.velocity_m_s);
          path.attitude = copy(model.trajectory.attitude);
        }
        motion.value.trajectory = {};
        motion.value.seakeeping.rao_path = {};
      }
      // SAR in the frequency domain: its own part, read in that mode and domain only.
      if (in.mode == Mode::sar && in.domain == SampleDomain::frequency) {
        finite3(check, in.sar.scene_reference_m, "sar.scene_reference_m");
        const std::array<double, 2>& support = in.sar.delay_support_s;
        check.require(
            std::isfinite(support[0]) && std::isfinite(support[1]) && support[0] <= support[1],
            "sar.delay_support_s",
            "must be finite with the earliest delay at or before the latest");
        check.positive(in.sar.frequency_step_hz, "sar.frequency_step_hz");
        if (!check.ok()) return check.status();
        data.sar = in.sar;
      }
      Status status = own_waveform(in.waveform, in.mode, in.domain, data.waveform, error);
      if (is_ok(status)) status = own_timing(in.timing, in.mode, in.domain, data.timing, error);
      if (is_ok(status)) status = own_antenna(in.antenna, data.antenna, error);
      if (is_ok(status)) status = own_receiver(in.receiver, data.receiver, error);
      if (is_ok(status)) status = own_capacity(in, data, error);
      if (is_ok(status) && count == 1) {
        data.platform.entity_id = in.platforms[0].entity_id;
        data.platform.motion = in.platforms[0].motion;
        status = own_trajectory(in.platforms[0].trajectory,
                                "platforms[0].trajectory.",
                                data.platform.trajectory,
                                error);
      }
      if (is_ok(status) && count == 2) {
        data.platform.entity_id = in.platforms[transmitter].entity_id;
        data.platform.index = transmitter;
        data.platform.motion = in.platforms[transmitter].motion;
        status = own_trajectory(in.platforms[transmitter].trajectory,
                                trajectory_path(transmitter),
                                data.platform.trajectory,
                                error);
        PlatformData& rx = data.receiver_platform.emplace();
        rx.entity_id = in.platforms[receiver].entity_id;
        rx.index = receiver;
        rx.motion = in.platforms[receiver].motion;
        if (is_ok(status))
          status = own_trajectory(in.platforms[receiver].trajectory,
                                  trajectory_path(receiver),
                                  rx.trajectory,
                                  error);
      }
      // The first dwell's targets and beams, checked and copied as update_targets() and
      // update_beam(side, beam) check and copy them.
      if (is_ok(status) && in.targets)
        status = own_targets(*in.targets, data.motions.size(), data.targets, error);
      if (is_ok(status))
        status = own_beam(in.beam.transmit, "beam.transmit.", data.transmit_beam, error);
      if (is_ok(status))
        status = own_beam(in.beam.receive, "beam.receive.", data.receive_beam, error);
      if (!is_ok(status)) return status;
      if (count != 2) sea_place(check, in);
      if (!check.ok()) return check.status();
      if (count == 2) bistatic_content(check, in);
      if (!check.ok()) return check.status();
      // Land clutter: the scenario allows it with modes pd and fmcw only.
      if (in.clutter) {
        if (in.mode == Mode::sar) {
          check.fail("clutter", "clutter applies to Mode::pulse_doppler and Mode::fmcw");
          return check.status();
        }
        status = own_clutter(*in.clutter, data.clutter.emplace(), error);
        if (!is_ok(status)) return status;
      }
      // Terrain: the scenario allows it with mode sar only. Two platforms are refused for it by
      // the bistatic rules (check_combination), as the scenario refuses bistatic terrain first.
      if (in.terrain) {
        if (in.mode != Mode::sar && count != 2) {
          check.fail("terrain", "terrain applies to Mode::sar");
          return check.status();
        }
        status = own_terrain(*in.terrain, data.terrain.emplace(), error);
        if (!is_ok(status)) return status;
      }
      status = own_sea_and_meshes(in, data, error);
      if (!is_ok(status)) return status;
      data.mode = in.mode;
      data.domain = in.domain;
      data.scene = in.scene;
      data.advanced = in.advanced;
      data.epoch = in.epoch;
      out = std::move(data);
      return success();
    });
  }

  Status check_combination(const ConfigData& config,
                           config::Error& error,
                           ClutterVerdict* cache) noexcept {
    return guarded(error, [&] {
      Checker c(error);
      const Timing& timing = config.timing.value;
      if (config.receiver_platform) bistatic_rules(c, config);
      if (config.mode == Mode::fmcw)
        ramp_rules(c, config);
      else
        pulse_rules(c, config);
      if (frequency_domain(config)) frequency_rules(c, config);
      if (config.receiver.value.phase_error &&
          config.receiver.value.phase_error->mode == PhaseErrorMode::table)
        c.require(static_cast<std::int64_t>(config.receiver.phase_rad.size()) == timing.pulses,
                  "receiver.phase_error.phase_rad",
                  "must hold one phase per pulse");
      // setup() checks the block size against its pulses (own_config); a later, shorter dwell
      // runs blocks of at most its pulses. A sea's clutter reads the block size as given
      // (sea_block), so with a sea every dwell is checked.
      if (sea_scatters(config))
        c.require(config.advanced.pulses_per_block <= timing.pulses,
                  "advanced.pulses_per_block",
                  "exceeds timing.pulses");
      // The direct path's transmit-to-element distance must be above 0: synthesis refuses a
      // zero distance at run time, which breaks the Simulator. This rule is an approximation of
      // that run-time test, not a guarantee. Monostatic: it compares the body-frame offsets as
      // the pipeline rounds them (the float of each receive component against the transmit
      // component; with no array both are the body origin), while the pipeline compares
      // scene-frame positions after the attitude's rotation and the float rounding at the
      // platform's position. So two different offsets can still coincide at run time (at a
      // large platform position), and equal offsets under a non-identity attitude, whose
      // direct leg would be about a nanometer, are refused. Bistatic: the centers ride two
      // platforms; the rule refuses a receive center on a transmit one (compared in the scene
      // frame as coincident_bistatic computes them) when both platforms stand still, and when
      // both move on the same trajectory or motion model, and does not foresee other moving
      // platforms whose centers meet at a pulse.
      if (config.advanced.synthesis.direct_path && !config.receiver_platform &&
          coincident(config.antenna))
        c.fail("advanced.synthesis.direct_path",
               "the direct path needs every receive element away from every transmit antenna: "
               "a receive array whose receive offsets are none of its transmit offsets (the "
               "body origin when none is given)");
      if (config.advanced.synthesis.direct_path && config.receiver_platform &&
          coincident_bistatic(config, *config.receiver_platform))
        c.fail("advanced.synthesis.direct_path",
               "the direct path needs the receive phase centers away from the transmit one: "
               "both platforms stand still, or move on the same trajectory, with a receive "
               "phase center on a transmit phase center");
      // A target and a platform that both stand still with the target exactly on a transmit or
      // receive phase center: the scatter stage's leg of length zero is a fault it only flags,
      // so the dwell would be corrupted without a report. The frequency domain certifies every
      // target's delay on the host (check_fd_geometry), which refuses this too.
      if (c.ok() && !frequency_domain(config)) {
        Vec3 transmitter{}, receiver{};
        Quat transmit_attitude{}, receive_attitude{};
        const PlatformData& receiving =
            config.receiver_platform ? *config.receiver_platform : config.platform;
        if (stationary(config, config.platform, transmitter, transmit_attitude) &&
            stationary(config, receiving, receiver, receive_attitude)) {
          std::vector<Vec3> sources, elements;
          phase_centers(config.antenna,
                        transmitter,
                        transmit_attitude,
                        receiver,
                        receive_attitude,
                        sources,
                        elements);
          sources.insert(sources.end(), elements.begin(), elements.end());
          const std::string target = static_target_on(config.targets, sources);
          if (!target.empty())
            c.fail(target,
                   "the target stands still on a transmit or receive phase center of a platform "
                   "that stands still: its scattering leg has zero length");
        }
      }
      // The schedule switches transmit antennas ramp by ramp only in a dechirped timeline.
      if (config.mode != Mode::fmcw && config.antenna.tx_offsets_body_m.size() > 1)
        c.fail("antenna.array.tx_offsets_body_m",
               "several transmit antennas take turns ramp by ramp in Mode::fmcw only",
               StatusCode::not_supported);
      // Land clutter refuses a block whose transmitter comes within half a patch spacing of a
      // patch center, or whose grazing span leaves a sigma0 table; at run time that would
      // break the Simulator. For a monostatic platform that stays at one position (no knots,
      // knots of one position and zero velocity, a linear model without velocity or a
      // stationary track) with a fixed attitude (or no offsets), every block's transmit phase
      // centers are the offsets turned by that attitude, so the rule is checked here. A
      // platform that turns in place is check_clutter_turning's (it needs the dwell's pulse
      // times); a platform that moves is not foreseen.
      Vec3 position{};
      Quat attitude{};
      if (c.ok() && config.clutter && !config.receiver_platform &&
          stationary(config, config.platform, position, attitude, true)) {
        const std::vector<Vec3> offsets = transmit_offsets(config.antenna);
        const bool fixed = stationary(config, config.platform, position, attitude) ||
                           std::all_of(offsets.begin(), offsets.end(), zero);
        if (fixed) {
          std::vector<Vec3> transmitters;
          for (const Vec3& offset : offsets) {
            const Vec3 turned = radio::rotate_array_offset(attitude.data(), offset.data());
            transmitters.push_back(
                {position[0] + turned[0], position[1] + turned[1], position[2] + turned[2]});
          }
          std::string path, message;
          const bool clear = cache ? clutter_clear_of(config, transmitters, path, message, *cache)
                                   : clutter_clear_of(config, transmitters, path, message);
          if (!clear) c.fail(path, message.c_str());
        }
      }
      // Terrain's rules: the band, a polarized antenna, the block size against the clutter's
      // block rows, footprint culling in the frequency domain only and the layer directory.
      if (c.ok() && config.terrain) {
        const Status terrain = check_terrain(config, error);
        if (!is_ok(terrain)) return terrain;
      }
      // The meshes' rules: no receive history, and their files as setup() read them.
      if (c.ok() && !config.meshes.empty()) {
        const Status meshes = check_meshes(config, error);
        if (!is_ok(meshes)) return meshes;
      }
      // The seakeeping models' RAO files as setup() read them.
      if (c.ok()) {
        const Status seakeeping = check_seakeeping(config, error);
        if (!is_ok(seakeeping)) return seakeeping;
      }
      // The sea's rules: no history pulses, the carrier against the clutter's band or
      // frequency, a polarized antenna and the block size.
      if (c.ok() && config.sea) return check_sea(config, error);
      return c.status();
    });
  }

  Status check_clutter_turning(const ConfigData& config,
                               const DwellIdentity& identity,
                               config::Error& error,
                               ClutterVerdict* cache) noexcept {
    return guarded(error, [&] {
      Checker c(error);
      Vec3 position{};
      Quat attitude{};
      const std::vector<Vec3> offsets = transmit_offsets(config.antenna);
      if (!config.clutter || config.receiver_platform ||
          !stationary(config, config.platform, position, attitude, true) ||
          stationary(config, config.platform, position, attitude) ||
          std::all_of(offsets.begin(), offsets.end(), zero))
        return success();
      // Turning in place takes knots (a stationary motion model has a fixed attitude).
      const TrajectoryData& path = config.platform.trajectory;
      std::vector<Vec3> transmitters;
      const auto add = [&](const Quat& turn) {
        for (const Vec3& offset : offsets) {
          const Vec3 turned = radio::rotate_array_offset(turn.data(), offset.data());
          transmitters.push_back(
              {position[0] + turned[0], position[1] + turned[1], position[2] + turned[2]});
        }
      };
      std::vector<double> times;
      if (transmit_times(config, times)) {
        for (const double time_s : times) {
          Quat turn{};
          if (knot_slerp(path, identity.epoch, time_s, turn)) add(turn);
        }
      } else {
        // Jittered pulses: every attitude, within the largest offset's norm on every axis.
        double reach = 0;
        for (const Vec3& offset : offsets)
          reach = std::max(reach, std::hypot(offset[0], offset[1], offset[2]));
        for (std::size_t axis = 0; axis < 3; ++axis)
          for (const double sign : {-1.0, 1.0}) {
            Vec3 corner = position;
            corner[axis] += sign * reach;
            transmitters.push_back(corner);
          }
      }
      std::string where, message;
      const bool clear = cache ? clutter_clear_of(config, transmitters, where, message, *cache)
                               : clutter_clear_of(config, transmitters, where, message);
      if (!clear) c.fail(where, message.c_str());
      return c.status();
    });
  }

  bool knot_attitude_at(const TrajectoryData& path, Epoch epoch, double offset_s, Quat& out) {
    return knot_slerp(path, epoch, offset_s, out);
  }

  void transmit_centers(const ConfigData& config,
                        const DwellIdentity& identity,
                        std::vector<double>& times,
                        std::vector<std::vector<Vec3>>& centers) {
    times.clear();
    centers.clear();
    std::vector<double> nominal;
    if (!transmit_times(config, nominal)) {
      // Jittered pulses: the nominal times, as the timeline schedules them before the draw (the
      // mode, the ramp and the timing are all transmit_times reads).
      ConfigData steady;
      steady.mode = config.mode;
      steady.domain = config.domain;
      steady.ramp = config.ramp;
      steady.timing = config.timing;
      steady.timing.value.jitter_bound_s = 0;
      transmit_times(steady, nominal);
    }
    const PlatformData& platform = config.platform;
    const TrajectoryData& path = platform.trajectory;
    std::vector<Vec3> velocities;
    if (!path.times_s.empty() && path.velocity_m_s.size() == path.times_s.size())
      velocities = path.velocity_m_s;
    else if (!path.times_s.empty() && !derive_velocities(path.times_s, path.position_m, velocities))
      return;
    const std::vector<Vec3> offsets = transmit_offsets(config.antenna);
    // TDM-MIMO: ramp i transmits from the antenna ramp.tx_sequence names for it, as the
    // schedule picks it.
    const std::vector<std::int64_t>& sequence = config.ramp.tx_sequence;
    const bool sequenced = config.mode == Mode::fmcw && !sequence.empty() && offsets.size() > 1;
    for (std::size_t index = 0; index < nominal.size(); ++index) {
      const double time_s = nominal[index];
      Vec3 position{0, 0, 0};
      Quat attitude{1, 0, 0, 0};
      if (!path.times_s.empty()) {
        scene::detail::KnotLocation at{};
        if (!is_ok(scene::detail::locate_knot(path.reference,
                                              path.times_s.data(),
                                              path.times_s.size(),
                                              identity.epoch,
                                              time_s,
                                              at)))
          continue;
        if (at.exact) {
          position = path.position_m[at.left];
        } else {
          Vec3 velocity{};
          scene::detail::hermite_knot(path.position_m[at.left].data(),
                                      velocities[at.left].data(),
                                      path.position_m[at.left + 1].data(),
                                      velocities[at.left + 1].data(),
                                      at.fraction,
                                      at.interval_s,
                                      position.data(),
                                      velocity.data());
        }
        if (!path.attitude.empty() && !knot_slerp(path, identity.epoch, time_s, attitude)) continue;
      } else if (platform.motion) {
        motion_pose(config, identity, *platform.motion, time_s, position, attitude);
      }
      std::vector<Vec3> row;
      for (std::size_t k = 0; k < offsets.size(); ++k) {
        if (sequenced && static_cast<std::size_t>(sequence[index % sequence.size()]) != k) continue;
        const Vec3 turned = radio::rotate_array_offset(attitude.data(), offsets[k].data());
        row.push_back({position[0] + turned[0], position[1] + turned[1], position[2] + turned[2]});
      }
      times.push_back(time_s);
      centers.push_back(std::move(row));
    }
  }

  bool platform_stationary(const ConfigData& config, Vec3& position, Quat& attitude) noexcept {
    try {
      return !config.receiver_platform && stationary(config, config.platform, position, attitude);
    } catch (...) {
      return false;
    }
  }

  std::int64_t code_length(const WaveformData& waveform) noexcept {
    switch (waveform.value.family) {
      case WaveformFamily::phase_code:
        return static_cast<std::int64_t>(waveform.chips.size());
      case WaveformFamily::barker:
      case WaveformFamily::polyphase:
        return waveform.value.chip_count;
      case WaveformFamily::barker13:
        return 13;
      default:
        return 0;
    }
  }

  void fit_capacity(ConfigData& config) noexcept {
    config.scene.max_targets = grow(
        config.scene.max_targets,
        static_cast<std::int64_t>(config.targets.targets.size() + config.targets.plain.size()));
    const auto knots = static_cast<std::int64_t>(std::max(
        {config.targets.targets.empty() ? 0 : config.targets.times_s.size(),
         config.platform.trajectory.times_s.size(),
         config.receiver_platform ? config.receiver_platform->trajectory.times_s.size() : 0}));
    config.scene.max_knots = grow(config.scene.max_knots, knots);
    // The pulse capacity, raised the same way within the bound check_capacity enforces.
    const Timing& timing = config.timing.value;
    if (timing.pulses > config.capacity.max_pulses)
      config.capacity.max_pulses =
          std::min(grow(config.capacity.max_pulses, timing.pulses),
                   std::max(timing.pulses, kInt32Max - 1 - timing.history_pulses));
    // The chip capacity, raised the same way within the bounds check_capacity enforces. A
    // family without chips keeps it (it does not read it). A Barker code never has more than
    // 13 chips, so for the Barker families a larger capacity (one raised for a longer code of
    // another family) is lowered to 13.
    const std::int64_t length = config.mode == Mode::fmcw ? 0 : code_length(config.waveform);
    const WaveformFamily family = config.waveform.value.family;
    const bool barker = family == WaveformFamily::barker || family == WaveformFamily::barker13;
    if (length > config.capacity.max_chips)
      config.capacity.max_chips =
          barker ? std::int64_t{13} : std::min(grow(config.capacity.max_chips, length), kInt32Max);
    else if (length > 0 && barker && config.capacity.max_chips > 13)
      config.capacity.max_chips = 13;
  }

  std::int64_t knot_capacity(const ConfigData& config) noexcept {
    return std::max<std::int64_t>(config.scene.max_knots, 1);
  }

  bool derive_velocities(std::span<const double> times_s,
                         std::span<const Vec3> positions,
                         std::vector<Vec3>& velocities) {
    const std::size_t count = positions.size();
    velocities.assign(count, Vec3{0, 0, 0});
    if (count < 2) return true;
    return is_ok(scene::detail::derive_knot_velocities(
        times_s.data(),
        count,
        [&](std::size_t i, int j) { return positions[i][static_cast<std::size_t>(j)]; },
        velocities.data()));
  }

  std::vector<double> scene_times(const TargetsData& targets) {
    return targets.targets.empty() ? std::vector<double>{0.0} : targets.times_s;
  }

  std::vector<std::pair<std::int64_t, double>> forward_scatter(const TargetsData& targets) {
    std::vector<std::pair<std::int64_t, double>> list;
    for (const TargetData& target : targets.targets)
      if (target.value.silhouette_area_m2)
        list.emplace_back(target.value.id, *target.value.silhouette_area_m2);
    for (const PlainTarget& target : targets.plain)
      if (target.silhouette_area_m2) list.emplace_back(target.id, *target.silhouette_area_m2);
    return list;
  }
}  // namespace curf::simulator_detail
