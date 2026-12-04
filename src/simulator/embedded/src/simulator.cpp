// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Simulator: the typed configuration, its pending updates, the prepared Session, the
 * choice between re-arming it and rebuilding it, and the dwell loop that gathers each block's
 * receive IQ into one dwell buffer.
 *
 * execute() takes the current configuration and the pending updates, checks the result
 * (combination rules, IDs, knot coverage, output storage) and applies it: in place through
 * one Session::rearm when the prepared pipeline can take every change (Session::restage for
 * the first dwell of the pipeline setup() built), new model parameters included (the
 * timeline's, the waveform's, the antennas' mounting and the receiver gain, taken from the
 * pipeline tree a rebuild would configure), otherwise by building a pipeline for the dwell,
 * configured with the dwell's epoch, collection ID and transmission-ID offset (FMCW: its first
 * window, moved by the offset) and, when the pipeline can restage, without the trajectory
 * targets, which it then takes as arrays with one Session::restage. A pipeline that cannot run
 * a second dwell at all (rearm_blocker, dwell.cpp) is built anew for every dwell after the
 * first. Either way the dwell is the same. Each completed block is gathered into one [channels,
 * pulses, samples] buffer at its window offset in the dwell's shape (dwell_shape, dwell.cpp).
 */
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <curf/signal/data.hpp>
#include <curf/simulation/data.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/runtime/planning.hpp>
#include <curf/simulator/runtime/run_context.hpp>
#include <curf/simulator/runtime/session.hpp>
#include <curf/simulator/scene/models.hpp>
#include <curf/simulator/simulator.hpp>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

#include "internal.hpp"
// curf.land_clutter.clutter's registration, from the land clutter core linked into the
// library (a private include path, not part of the installed SDK).
#include "land_clutter/stage/mechanism.hpp"
// curf.terrain.surface and curf.terrain.clutter's registrations, from the terrain core and
// the terrain mechanism linked into the library.
#include "mechanism/clutter_registration.hpp"
#include "model/surface_registration.hpp"
#include "placement/placement_registration.hpp"
// curf.ocean_surface.sea's and curf.sea_clutter.ocean's registrations, from the
// ocean-surface model library and the sea-clutter mechanism linked into the library.
#include "mechanism/ocean_registration.hpp"
#include "model/sea_registration.hpp"
#if defined(CURF_SIMULATOR_RECEIVER_HW)
#include "src/registration.hpp"
#endif

#if defined(CURF_SIMULATOR_TEST_HOOKS)
// Test build: CURF_SIMULATOR_MARK starts a steady_clock mark, and CURF_SIMULATOR_LAP sets
// the dwell profile's `field` to the milliseconds since `mark`, then moves `mark` to now. The
// shipped build has no profile and no clock reads: both expand to nothing. The argument of
// CURF_SIMULATOR_MARK names the variable it declares, so it cannot be parenthesized.
// NOLINTNEXTLINE(bugprone-macro-parentheses)
#define CURF_SIMULATOR_MARK(mark) auto mark = std::chrono::steady_clock::now()
#define CURF_SIMULATOR_LAP(mark, field) (profile.field = lap(mark))
#else
#define CURF_SIMULATOR_MARK(mark) static_cast<void>(0)
#define CURF_SIMULATOR_LAP(mark, field) static_cast<void>(0)
#endif

namespace curf {
  namespace {
    using namespace simulator_detail;

#if defined(CURF_SIMULATOR_TEST_HOOKS)
    // Milliseconds from `mark` to now; `mark` moves to now.
    double lap(std::chrono::steady_clock::time_point& mark) noexcept {
      const auto now = std::chrono::steady_clock::now();
      const double ms = std::chrono::duration<double, std::milli>(now - mark).count();
      mark = now;
      return ms;
    }
#endif

    constexpr std::int64_t kInt64Max = std::numeric_limits<std::int64_t>::max();

    // ComposerOptions::builtins: the simulation models, land clutter, terrain (the surface, its
    // objects and its clutter), the sea (the ocean surface and its clutter), the vessel wakes
    // and, when built, the complex scene (meshes) and the receiver hardware effects; nothing is
    // loaded from disk.
    int register_builtins(curf_registry* registry, const curf_host_info* /*host*/) {
      if (!is_ok(scene::register_types(*registry))) return 1;
      if (!is_ok(land_clutter::register_clutter(*registry))) return 1;
      if (!is_ok(terrain::register_models(*registry))) return 1;
      if (!is_ok(terrain::register_placement_model(*registry))) return 1;
      if (!is_ok(terrain::register_clutter_model(*registry))) return 1;
      if (scatterer_tables_available() && !is_ok(register_complex_scene(*registry))) return 1;
      if (!is_ok(ocean_surface::register_models(*registry))) return 1;
      if (!is_ok(sea_clutter::register_ocean_mechanism(*registry))) return 1;
      if (!is_ok(register_wakes(*registry))) return 1;
#if defined(CURF_SIMULATOR_RECEIVER_HW)
      if (!is_ok(receiver_hw::register_effects(*registry))) return 1;
#endif
      return 0;
    }

    void describe(config::Error& error, const char* path, const char* message) noexcept {
      std::snprintf(error.path, sizeof(error.path), "%s", path);
      std::snprintf(error.message, sizeof(error.message), "%s", message ? message : "");
    }

    // Keep a status's message as the detail when nothing more specific was recorded: the
    // message may point into a Session that is released later.
    void note(config::Error& error, Status status) noexcept {
      if (!error.message[0])
        std::snprintf(error.message,
                      sizeof(error.message),
                      "%s",
                      status.message ? status.message : "");
    }

    // `status` with a static message.
    Status stable(Status status, const char* message) noexcept { return {status.code, message}; }

    // The static message of a runtime failure.
    const char* failure_message(StatusCode code) noexcept {
      switch (code) {
        case StatusCode::out_of_memory:
          return "the Simulator is out of memory";
        case StatusCode::cuda_error:
          return "a CUDA operation of the Simulator failed";
        case StatusCode::io_error:
          return "an I/O operation of the Simulator failed";
        case StatusCode::internal:
          return "the Simulator failed internally";
        default:
          return "the Simulator's dwell failed";
      }
    }

    // The codes of a refusal: the input does not fit a rule, a feature or a limit. The
    // Session reports device faults as cuda_error, out_of_memory or internal, and I/O faults
    // as io_error; the thread's CUDA error state, which the caller may own, is not consulted.
    bool refusal_code(StatusCode code) noexcept {
      return code == StatusCode::invalid_argument || code == StatusCode::work_limit ||
             code == StatusCode::not_supported;
    }

    // Whether a configure failure is a refusal of the pipeline document (the input): the
    // document or a factory refused it with a refusal code.
    bool configure_refusal(CompositionFailureOrigin origin, StatusCode code) noexcept {
      return (origin == CompositionFailureOrigin::configuration ||
              origin == CompositionFailureOrigin::factory) &&
             refusal_code(code);
    }

    // Whether a prepare failure is a refusal: the memory plan, budgets or work limits do not
    // fit the configuration.
    bool prepare_refusal(StatusCode code) noexcept { return refusal_code(code); }

    // Whether a re-arm failure is a refusal of its check phase, which changed nothing.
    bool rearm_refusal(StatusCode code) noexcept { return refusal_code(code); }

    // Clear a non-sticky CUDA error left pending in the calling thread before the pipeline
    // runs: its kernel-launch checks read the thread's last error and would report the
    // caller's error as their own failure. A sticky error (a device fault) stays, and the
    // pipeline reports it.
    void take_pending_error() noexcept { (void)cudaGetLastError(); }

    // Clear a CUDA error this call caused, unless an error was already pending when the call
    // began (`pending`): that one belongs to the caller, and is left in place.
    void clear_own_error(cudaError_t pending) noexcept {
      if (pending == cudaSuccess) (void)cudaGetLastError();
    }

    // A pipeline name as the Session's string type.
    constexpr ParamString name(std::string_view value) noexcept {
      return {value.data(), value.size()};
    }

    // Memory the host reads directly.
    bool host_readable(Device device) noexcept {
      return device == Device::host || device == Device::host_pinned ||
             device == Device::cuda_managed;
    }

    // Memory only the host reads.
    bool host_only(Device device) noexcept {
      return device == Device::host || device == Device::host_pinned;
    }

    // channels * windows * samples * 8 bytes, or false when it overflows.
    bool dwell_bytes(const DwellShape& shape, std::size_t& bytes) noexcept {
      constexpr std::size_t kMaximum = std::numeric_limits<std::size_t>::max();
      std::size_t result = 8;
      for (const std::int64_t factor : {shape.channels, shape.windows, shape.samples}) {
        if (factor < 1) return false;
        const auto value = static_cast<std::size_t>(factor);
        if (result > kMaximum / value) return false;
        result *= value;
      }
      bytes = result;
      return true;
    }

    // Values compare bit for bit: an update leaves a value unchanged only when it keeps its
    // exact representation, so -0.0 against 0.0, or another NaN payload, is a change.
    bool same(double a, double b) noexcept {
      return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
    }
    template <std::size_t N>
    bool same(const std::array<double, N>& a, const std::array<double, N>& b) noexcept {
      return std::ranges::equal(a, b, [](double x, double y) { return same(x, y); });
    }
    bool same(const std::vector<double>& a, const std::vector<double>& b) noexcept {
      return std::ranges::equal(a, b, [](double x, double y) { return same(x, y); });
    }
    template <std::size_t N>
    bool same(const std::vector<std::array<double, N>>& a,
              const std::vector<std::array<double, N>>& b) noexcept {
      return std::ranges::equal(a,
                                b,
                                [](const std::array<double, N>& x, const std::array<double, N>& y) {
                                  return same(x, y);
                                });
    }

    bool same(const Stc& a, const Stc& b) noexcept;
    bool same(const Noise& a, const Noise& b) noexcept;
    bool same(const PhaseError& a, const PhaseError& b) noexcept;
    bool same(const Filter& a, const Filter& b) noexcept;
    bool same(const IqImbalance& a, const IqImbalance& b) noexcept;
    bool same(const Adc& a, const Adc& b) noexcept;
    bool same(const Correction& a, const Correction& b) noexcept;
    bool same(const std::array<Complex, 2>& a, const std::array<Complex, 2>& b) noexcept;
    template <class T>
    bool same(const std::optional<T>& a, const std::optional<T>& b) noexcept {
      return a.has_value() == b.has_value() && (!a || same(*a, *b));
    }

    // Timing that runs the same collections; the collection ID is the Simulator's counter.
    // Without jitter the seed draws nothing (each jitter is 0 times a draw), so it is compared
    // only with a jitter bound.
    bool same(const TimingData& a, const TimingData& b) noexcept {
      const Timing &x = a.value, &y = b.value;
      return same(x.prf_hz, y.prf_hz) && x.pulses == y.pulses && x.samples == y.samples &&
             same(x.sample_rate_hz, y.sample_rate_hz) && same(x.sample_delay_s, y.sample_delay_s) &&
             x.history_pulses == y.history_pulses && x.first_window == y.first_window &&
             same(x.jitter_bound_s, y.jitter_bound_s) &&
             (x.jitter_bound_s == 0 || x.jitter_seed == y.jitter_seed) &&
             a.transmission_ids == b.transmission_ids && same(a.pri_pattern_s, b.pri_pattern_s) &&
             same(a.pulse_times_s, b.pulse_times_s);
    }

    // Waveforms with the same carrier, peak power and transmit loss: the timeline's values.
    bool same_transmit(const WaveformData& a, const WaveformData& b) noexcept {
      const Waveform &x = a.value, &y = b.value;
      return same(x.carrier_hz, y.carrier_hz) && same(x.peak_power_w, y.peak_power_w) &&
             same(x.tx_loss, y.tx_loss);
    }

    // Waveforms equal apart from their chips and their transmit values (same_transmit). The
    // owned copies hold defaults in the fields their family does not read (own_waveform); a
    // polyphase code keeps its sequence_index, which only zadoff_chu reads.
    bool same_form_but_chips(const WaveformData& a, const WaveformData& b) noexcept {
      const Waveform &x = a.value, &y = b.value;
      const bool root =
          x.family == sim::WaveformFamily::polyphase && x.code == sim::PolyphaseCode::zadoff_chu;
      return x.family == y.family && same(x.duration_s, y.duration_s) &&
             same(x.bandwidth_hz, y.bandwidth_hz) && same(x.sigma_s, y.sigma_s) &&
             same(x.support_sigma, y.support_sigma) &&
             same(x.support_origin_s, y.support_origin_s) &&
             same(x.chip_duration_s, y.chip_duration_s) && x.chip_count == y.chip_count &&
             x.code == y.code && (!root || x.sequence_index == y.sequence_index) &&
             same(x.sample_rate_hz, y.sample_rate_hz) && x.num_steps == y.num_steps &&
             same(x.step_duration_s, y.step_duration_s) &&
             same(x.frequency_step_hz, y.frequency_step_hz) &&
             same(x.start_frequency_hz, y.start_frequency_hz) &&
             same(x.frequency_offset_hz, y.frequency_offset_hz) &&
             same(x.pulse_energy_s, y.pulse_energy_s) &&
             x.maximum_setup_bytes == y.maximum_setup_bytes;
    }

    bool same(const Stc& a, const Stc& b) noexcept {
      return same(a.range_m, b.range_m) && same(a.exponent, b.exponent) &&
             same(a.max_attenuation_db, b.max_attenuation_db);
    }
    bool same(const Noise& a, const Noise& b) noexcept {
      return a.mode == b.mode && same(a.system_loss, b.system_loss) &&
             same(a.temperature_k, b.temperature_k) && same(a.noise_factor, b.noise_factor) &&
             same(a.bandwidth_hz, b.bandwidth_hz) && same(a.rms_sqrt_w, b.rms_sqrt_w);
    }
    bool same(const PhaseError& a, const PhaseError& b) noexcept {
      return a.mode == b.mode && same(a.quadratic_rad, b.quadratic_rad) &&
             same(a.cubic_rad, b.cubic_rad);
    }
    bool same(const Filter& a, const Filter& b) noexcept {
      return a.family == b.family && a.order == b.order && same(a.cutoff_hz, b.cutoff_hz) &&
             same(a.ripple_db, b.ripple_db) && a.compensate_delay == b.compensate_delay;
    }
    bool same(const IqImbalance& a, const IqImbalance& b) noexcept {
      return same(a.gain_i, b.gain_i) && same(a.gain_q, b.gain_q) &&
             same(a.quadrature_error_rad, b.quadrature_error_rad);
    }
    bool same(const Adc& a, const Adc& b) noexcept {
      return a.bits == b.bits && same(a.noise_lsb, b.noise_lsb) &&
             same(a.headroom_db, b.headroom_db) && same(a.full_scale_sqrt_w, b.full_scale_sqrt_w);
    }
    bool same(const Correction& a, const Correction& b) noexcept {
      return same(a.coefficient, b.coefficient);
    }
    // Receivers equal apart from the value of their gain, which both have or both lack: the
    // chain keeps its effects.
    bool same_but_gain(const ReceiverData& a, const ReceiverData& b) noexcept {
      const Receiver &x = a.value, &y = b.value;
      return same(x.gate_s, y.gate_s) && same(x.stc, y.stc) && same(x.noise, y.noise) &&
             same(x.phase_error, y.phase_error) && same(x.filter, y.filter) &&
             x.gain.has_value() == y.gain.has_value() && same(x.iq, y.iq) &&
             same(x.dc_sqrt_w, y.dc_sqrt_w) && same(x.adc, y.adc) &&
             same(x.correction, y.correction) && same(a.phase_rad, b.phase_rad) &&
             a.source_id == b.source_id && a.correction_id == b.correction_id &&
             same(a.blanks_s, b.blanks_s);
    }
    bool same(const ReceiverData& a, const ReceiverData& b) noexcept {
      return same_but_gain(a, b) && same(a.value.gain, b.value.gain);
    }
    bool same(const Beam& a, const Beam& b) noexcept {
      return same(a.azimuth_rad, b.azimuth_rad) && same(a.elevation_rad, b.elevation_rad);
    }
    // Patterns that configure the same antenna model. The owned copies hold defaults in the
    // fields the type, family and polarization kind do not read (own_antenna), so the whole
    // value is compared. A table's fields are compared by their storage: the update shares the
    // applied storage when its grid is equal bit for bit and installs new storage otherwise,
    // and the applied configuration does not change while the update is pending, so storage
    // that differs holds another grid (PatternData).
    bool same(const AntennaPattern& a, const AntennaPattern& b) noexcept {
      const AntennaTable &s = a.table, &t = b.table;
      const Polarization &p = a.polarization, &q = b.polarization;
      return a.type == b.type && a.family == b.family &&
             same(a.az_beamwidth_rad, b.az_beamwidth_rad) &&
             same(a.el_beamwidth_rad, b.el_beamwidth_rad) && same(a.az_null_rad, b.az_null_rad) &&
             same(a.el_null_rad, b.el_null_rad) && same(a.az_exponent, b.az_exponent) &&
             same(a.el_exponent, b.el_exponent) && same(a.power_gain, b.power_gain) &&
             same(a.pattern_to_body, b.pattern_to_body) && p.kind == q.kind &&
             same(p.angle_rad, q.angle_rad) && same(p.jones, q.jones) &&
             same(s.reference_frequency_hz, t.reference_frequency_hz) &&
             same(s.outside_h, t.outside_h) && same(s.outside_v, t.outside_v);
    }
    bool same(const PatternData& a, const PatternData& b) noexcept {
      return same(a.value, b.value) &&
             (a.value.type != sim::AntennaType::table ||
              (same(a.azimuth_rad, b.azimuth_rad) && same(a.elevation_rad, b.elevation_rad) &&
               a.field_h == b.field_h && a.field_v == b.field_v));
    }
    bool same(const std::array<Complex, 2>& a, const std::array<Complex, 2>& b) noexcept {
      return same(a[0], b[0]) && same(a[1], b[1]);
    }
    // The receive elements and the transmit antennas: the channel count and the phase centers.
    bool same_array(const AntennaData& a, const AntennaData& b) noexcept {
      return a.has_array == b.has_array && same(a.rx_offsets_body_m, b.rx_offsets_body_m) &&
             same(a.tx_offset_body_m, b.tx_offset_body_m) &&
             same(a.tx_offsets_body_m, b.tx_offsets_body_m);
    }

    // Whether the pipeline reads a side's beam: an isotropic pattern ignores it.
    bool beam_read(const PatternData& pattern) noexcept {
      return pattern.value.type != sim::AntennaType::isotropic;
    }

    // Whether a model of `config` keeps a motion clock that the pipeline pins to the first
    // dwell's start (DwellIdentity::motion_origin): land clutter's internal motion, the motion
    // models' references, the plain scene's anchor and the meshes' own linear motion. A restage
    // moves the collection, not these clocks, so the first dwell at another start than the prepared
    // one needs a pipeline built for it.
    bool motion_clocks(const ConfigData& config) noexcept {
      // A mesh's own linear motion is referenced to the first dwell's start (meshes_edit).
      return config.clutter.has_value() || !config.motions.empty() || plain_scene(config) ||
             !config.meshes.empty();
    }
    bool same(const TrajectoryData& a, const TrajectoryData& b) noexcept {
      return a.reference.gps_ns == b.reference.gps_ns && same(a.times_s, b.times_s) &&
             same(a.position_m, b.position_m) && same(a.velocity_m_s, b.velocity_m_s) &&
             same(a.attitude, b.attitude);
    }

    // Forward-scatter lists that configure the same RCS model.
    bool same(const std::vector<std::pair<std::int64_t, double>>& a,
              const std::vector<std::pair<std::int64_t, double>>& b) noexcept {
      if (a.size() != b.size()) return false;
      for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i].first != b[i].first || !same(a[i].second, b[i].second)) return false;
      return true;
    }

    // Holds the Simulator's call reservation; a second concurrent call fails.
    class Reservation {
     public:
      explicit Reservation(std::atomic<bool>& busy) noexcept
          : busy_(busy), held_(!busy.exchange(true, std::memory_order_acquire)) {}
      ~Reservation() {
        if (held_) busy_.store(false, std::memory_order_release);
      }
      Reservation(const Reservation&) = delete;
      Reservation& operator=(const Reservation&) = delete;
      [[nodiscard]] bool held() const noexcept { return held_; }

     private:
      std::atomic<bool>& busy_;
      bool held_;
    };

    // Makes logical device 0 current for one call and restores the caller's current device.
    class DeviceGuard {
     public:
      DeviceGuard() noexcept {
        cudaError_t result = cudaGetDevice(&previous_);
        if (result == cudaSuccess && previous_ != 0) {
          result = cudaSetDevice(0);
          restore_ = result == cudaSuccess;
        }
        status_ = cuda_status(result);
      }
      ~DeviceGuard() {
        if (restore_) (void)cudaSetDevice(previous_);
      }
      DeviceGuard(const DeviceGuard&) = delete;
      DeviceGuard& operator=(const DeviceGuard&) = delete;
      // success(), or the CUDA failure, with its detail in `error`.
      Status check(config::Error& error) const noexcept {
        if (is_ok(status_)) return status_;
        describe(error, "", status_.message);
        return stable(status_, "logical CUDA device 0 cannot be made current");
      }

     private:
      int previous_ = 0;
      bool restore_ = false;
      Status status_ = success();
    };

    // Wait a little when a pass of the dwell loop made no progress: yield at first, then
    // sleep for a growing interval, so a long dwell does not keep a core busy.
    void idle_wait(int passes) noexcept {
      try {
        if (passes < 4)
          std::this_thread::yield();
        else
          std::this_thread::sleep_for(
              std::chrono::microseconds(std::min(5 << std::min(passes - 4, 5), 50)));
      } catch (...) {
        // A sleep that cannot be timed falls back to a yield.
        std::this_thread::yield();
      }
    }

    constexpr Status kBusy = work_limit("another Simulator call is active");
    constexpr Status kNotSetUp = invalid("the Simulator is not set up");
  }  // namespace

  struct simulator_detail::SimulatorImpl {
    enum class State : std::uint8_t { empty, ready, broken };

    std::atomic<bool> busy{false};
    mutable config::Error error{};
    State state = State::empty;
    StatusCode broken_code = StatusCode::ok;
    const char* broken_message = "";
    config::Error broken_error{};

    // The applied configuration and the updates not applied yet.
    ConfigData current;
    std::optional<TimingData> pending_timing;
    std::optional<WaveformData> pending_waveform;
    std::optional<ReceiverData> pending_receiver;
    std::optional<AntennaData> pending_antenna;
    std::optional<Beam> pending_transmit_beam, pending_receive_beam;
    // Whether each side's pending beam came from the one-argument update_beam, whose refusals
    // name "beam." rather than the side's "beam.transmit." or "beam.receive.".
    bool transmit_beam_both = false, receive_beam_both = false;
    std::optional<TargetsData> pending_targets;
    // The monostatic platform's or the transmitter's trajectory, and the receiver's.
    std::optional<TrajectoryData> pending_platform, pending_receiver_platform;

    // Dwells run since setup, the last one, and the running dwell identity.
    std::int64_t dwell = 0;
    bool has_dwell = false;
    Epoch last_start{};
    std::int64_t last_duration_ns = 0;
    std::int64_t id_offset = 0;
    std::int64_t collection = 1;
    // Start of the first dwell after setup(): the land clutter's internal-motion origin.
    Epoch first_start{};
    // The last verdict of the land clutter's geometry pre-check (check_combination), which an
    // unchanged dwell reuses.
    ClutterVerdict clutter_verdict;

    // The prepared pipeline: `fresh` while it has not run a dwell yet, and the identity of the
    // dwell it was built for (its epoch, collection ID and transmission-ID offset).
    Stream stream;
    std::unique_ptr<Session> session;
    RunContextOwner context;
    bool fresh = false;
    DwellIdentity prepared{};
    std::size_t signal_node = 0, signal_port = 0, pulse_node = 0, pulse_port = 0;

    // Output storage and the last dwell.
    OutputStorage storage{};
    void* device_buffer = nullptr;
    std::size_t device_capacity = 0;
    void* host_buffer = nullptr;
    std::size_t host_capacity = 0;
    // The pulses the library's buffers are sized for: capacity.max_pulses as setup() resolved
    // it. A capacity that a longer dwell raised later (fit_capacity doubles it) decides only
    // when a pulse count rebuilds; it reserves no memory.
    std::int64_t reserve_pulses = 0;
    // The bytes of a dwell of reserve_pulses pulses, for the pinned copy.
    std::size_t host_reserve = 0;
    bool host_copied = false;
    bool output_valid = false;
    DwellOutput output{};
    std::vector<double> pulse_times;
    std::vector<PulseInfo> pulse_infos;
    // The transmit and receive phase center of each pulse of the last dwell (collection()).
    std::vector<Vec3> transmit_positions, receive_positions;
    double noise_power = 0;
    // The receive signal's sample axis as the last dwell's blocks declared it (collection()):
    // its first value and step (frequency domain: Hz).
    double axis0 = 0, axis_step = 0;
    // How the last dwell was applied (last_dwell(), and the test record): its route, and the
    // static reason when it was rebuilt ("" otherwise). Set only by a dwell that ran.
    Route last_route = Route::prepared;
    const char* last_reason = "";

    // The dwell being gathered: its shape and the nominal ID of each pulse.
    DwellShape shape;
    std::vector<std::int64_t> window_ids;

#if defined(CURF_SIMULATOR_TEST_HOOKS)
    // The tests' probe and record of the last dwell (internal.hpp), in the test build only.
    Probe probe;
    DwellRecord record;
    std::vector<std::int64_t> listed_ids;
    std::string rearm_refusal_message;
    DwellProfile profile;
#else
    // The shipped build has no probe: every test branch below is constant and removed.
    static constexpr Probe probe{};
#endif

    ~SimulatorImpl() { teardown(); }

    bool pending() const noexcept {
      return pending_timing || pending_waveform || pending_receiver || pending_antenna ||
             pending_transmit_beam || pending_receive_beam || pending_targets || pending_platform ||
             pending_receiver_platform;
    }

    void clear_pending() noexcept {
      pending_timing.reset();
      pending_waveform.reset();
      pending_receiver.reset();
      pending_antenna.reset();
      pending_transmit_beam.reset();
      pending_receive_beam.reset();
      transmit_beam_both = receive_beam_both = false;
      pending_targets.reset();
      pending_platform.reset();
      pending_receiver_platform.reset();
    }

    // Close the Session, then drain the run context before the Session (whose
    // streams it registered) is destroyed.
    void release_session() noexcept {
      if (session) (void)session->close();
      if (context.valid()) (void)context.drain();
      session.reset();
      context = RunContextOwner{};
      fresh = false;
    }

    // The consumer stream is synchronized first, so no copy into the dwell buffer is still
    // running when the pipeline and the buffers go.
    void teardown() noexcept {
      if (stream.valid()) (void)stream.synchronize();
      release_session();
      if (device_buffer) (void)cudaFree(device_buffer);
      if (host_buffer) (void)cudaFreeHost(host_buffer);
      device_buffer = host_buffer = nullptr;
      device_capacity = host_capacity = 0;
      output_valid = host_copied = false;
      output = {};
      stream.reset();
    }

    // A runtime failure: keep its detail, wait for the copies already queued into the dwell
    // buffer (so none writes after the call returns), release the pipeline and stay broken.
    Status fail(Status status) noexcept {
      if (stream.valid()) (void)stream.synchronize();
      note(error, status);
      broken_code = status.code == StatusCode::ok ? StatusCode::internal : status.code;
      broken_message = failure_message(broken_code);
      if (!error.message[0]) describe(error, "", broken_message);
      broken_error = error;
      state = State::broken;
      release_session();
      output_valid = host_copied = false;
      return stored();
    }

    Status stored() const noexcept {
      error = broken_error;
      return {broken_code, broken_message};
    }

    // Common entry of a call that needs a set-up, unbroken Simulator.
    Status usable() const noexcept {
      if (state == State::broken) return stored();
      error = {};
      if (state == State::empty) {
        describe(error, "", "call setup() first");
        return kNotSetUp;
      }
      return success();
    }

    // The configuration the next dwell runs: current plus pending updates. Each part is
    // copied once, from the pending update when there is one; the pending updates stay, so
    // a refused dwell keeps them.
    ConfigData next_config() const {
      ConfigData next;
      next.mode = current.mode;
      next.domain = current.domain;
      next.ramp = current.ramp;
      next.timing = pending_timing ? *pending_timing : current.timing;
      next.waveform = pending_waveform ? *pending_waveform : current.waveform;
      // A table's fields are shared, not copied (PatternData).
      next.antenna = pending_antenna ? *pending_antenna : current.antenna;
      next.receiver = pending_receiver ? *pending_receiver : current.receiver;
      next.platform.entity_id = current.platform.entity_id;
      next.platform.index = current.platform.index;
      next.platform.trajectory = pending_platform ? *pending_platform : current.platform.trajectory;
      // A trajectory update replaces the platform's motion model, with or without knots.
      next.platform.motion = pending_platform ? std::nullopt : current.platform.motion;
      if (current.receiver_platform) {
        PlatformData& receiver = next.receiver_platform.emplace();
        receiver.entity_id = current.receiver_platform->entity_id;
        receiver.index = current.receiver_platform->index;
        receiver.trajectory = pending_receiver_platform ? *pending_receiver_platform
                                                        : current.receiver_platform->trajectory;
        receiver.motion =
            pending_receiver_platform ? std::nullopt : current.receiver_platform->motion;
      }
      next.scene = current.scene;
      next.advanced = current.advanced;
      next.transmit_beam = pending_transmit_beam ? *pending_transmit_beam : current.transmit_beam;
      next.receive_beam = pending_receive_beam ? *pending_receive_beam : current.receive_beam;
      next.targets = pending_targets ? *pending_targets : current.targets;
      next.epoch = current.epoch;
      next.clutter = current.clutter;
      next.motions = current.motions;
      next.sar = current.sar;
      next.terrain = current.terrain;
      next.sea = current.sea;
      next.meshes = current.meshes;
      next.mesh_scene = current.mesh_scene;
      next.wakes = current.wakes;
      next.capacity = current.capacity;
      fit_capacity(next);
      return next;
    }

    // Where the next dwell starts by default; false when that leaves the Epoch range.
    bool default_start(Epoch& start) const noexcept {
      if (!has_dwell) {
        start = current.epoch;
        return true;
      }
      if (last_start.gps_ns > kInt64Max - last_duration_ns) return false;
      start = Epoch{last_start.gps_ns + last_duration_ns};
      return true;
    }

    // The dwell the next execute() runs, for next_dwell().
    Status next_dwell(NextDwell& out) const noexcept {
      try {
        const TimingData& timing = pending_timing ? *pending_timing : current.timing;
        DwellTiming collection_timing;
        Status status = dwell_timing(current, timing, collection_timing);
        if (!is_ok(status)) {
          describe(error, "timing", status.message);
          return status;
        }
        NextDwell next;
        if (!default_start(next.start) ||
            next.start.gps_ns > kInt64Max - collection_timing.end_ns) {
          describe(error, "start", "the next dwell would leave the Epoch range");
          return invalid("the next dwell would leave the Epoch range");
        }
        next.duration_s = static_cast<double>(collection_timing.end_ns) * 1e-9;
        next.first_query_s = collection_timing.first_query_s;
        next.last_query_s = collection_timing.last_query_s;
        out = next;
        return success();
      } catch (const std::bad_alloc&) {
        describe(error, "", "out of memory");
        return failure(StatusCode::out_of_memory, "the Simulator is out of memory");
      } catch (...) {
        // Any other exception is internal; nothing changed.
        describe(error, "", "the Simulator failed internally");
        return failure(StatusCode::internal, "the Simulator failed internally");
      }
    }

    // One trajectory's knots as the flat [knots, 3] and [knots, 4] arrays of a re-arm.
    struct Flattened {
      std::vector<double> positions, velocities, attitudes;
      void assign(const TrajectoryData& path) {
        positions.reserve(3 * path.position_m.size());
        velocities.reserve(3 * path.velocity_m_s.size());
        attitudes.reserve(4 * path.attitude.size());
        for (const simulator_detail::Vec3& row : path.position_m)
          positions.insert(positions.end(), row.begin(), row.end());
        for (const simulator_detail::Vec3& row : path.velocity_m_s)
          velocities.insert(velocities.end(), row.begin(), row.end());
        for (const simulator_detail::Quat& row : path.attitude)
          attitudes.insert(attitudes.end(), row.begin(), row.end());
      }
    };

    // What one dwell changes in the prepared pipeline. `restage` applies it to the pipeline as
    // setup() built it, before its first dwell, keeping that dwell's identity.
    struct Changes {
      Route route = Route::rebuilt;  // Route of internal.hpp
      const char* reason = "";
      bool targets = false, platform = false, receiver_platform = false, chips = false;
      bool restage = false;
      // New parameters for the transmit and receive antennas (their side's beam turns the
      // mounting), the receiver gain, the timeline (the carrier, peak power and transmit loss;
      // the pulse timing, pulse count, transmission IDs and range gate start) and the waveform
      // (its family's parameters, the code and its length within capacity.max_chips).
      bool transmit_beam = false, receive_beam = false, gain = false, transmit = false,
           timing = false, waveform = false;

      [[nodiscard]] bool params() const noexcept {
        return transmit_beam || receive_beam || gain || transmit || timing || waveform;
      }
    };

    // The arrays a DwellUpdate's spans point into while the Session reads them.
    struct UpdateArrays {
      std::vector<PointTarget> points;
      std::vector<double> times, positions, velocities;
      std::optional<DwellTargets> targets;
      std::vector<c128> chip_values;
      std::optional<DwellChips> chips;
      // Up to two motion entries: the monostatic platform or the transmitter, and the receiver.
      std::array<Flattened, 2> flattened;
      std::array<DwellMotion, 2> motions{};
      // The dwell's pipeline tree, whose model parameters the parameter entries view.
      std::optional<PipelineBuild> build;
      std::vector<DwellParams> parameters;
    };

    // The re-arm or restage of `changes` for `next`, starting at `start` (absent: the
    // pipeline's default), into `update` with its arrays in `arrays`. New model parameters
    // come from the pipeline built for the dwell `identity`, as a rebuild would configure
    // them. The timeline's carry that dwell's epoch, collection ID and transmission-ID offset,
    // which the timeline ignores: the re-arm or restage sets its identity.
    static Status update_of(const ConfigData& next,
                            std::optional<Epoch> start,
                            const Changes& changes,
                            UpdateArrays& arrays,
                            DwellUpdate& update,
                            const DwellIdentity& identity = {}) {
      update.start = start;
      if (changes.params()) {
        config::Error detail{};
        PipelineBuild& build = arrays.build.emplace();
        const Status status = build_pipeline(next, identity, build, detail, TargetsIn::arrays);
        if (!is_ok(status)) return status;
        const ParamTree* models = build.pipeline.find("models");
        const auto add = [&](std::string_view model_name) {
          const ParamTree* model = models != nullptr ? models->find(model_name) : nullptr;
          const ParamTree* params = model != nullptr ? model->find("params") : nullptr;
          if (params == nullptr) return false;
          arrays.parameters.push_back({name(model_name), params->view()});
          return true;
        };
        // An isotropic pattern ignores the beam (beam_read): its parameters do not change.
        bool found = true;
        if (changes.transmit_beam) found = add(kTransmitAntennaModel) && found;
        if (changes.receive_beam) found = add(kReceiveAntennaModel) && found;
        if (changes.gain) found = add(kGainModel) && found;
        if (changes.transmit || changes.timing) found = add(kTimelineModel) && found;
        if (changes.waveform) found = add(kWaveformModel) && found;
        // A refusal: the dwell falls back to a rebuild.
        if (!found) return unsupported("the pipeline lacks a changed model");
        update.params = arrays.parameters;
      }
      if (changes.targets) {
        const TargetsData& data = next.targets;
        arrays.times = scene_times(data);
        bool any_velocity = false, every_velocity = true;
        for (const TargetData& target : data.targets) {
          any_velocity = any_velocity || !target.velocity_m_s.empty();
          every_velocity = every_velocity && !target.velocity_m_s.empty();
        }
        // One allocation each for the flat [targets, knots, 3] arrays.
        const std::size_t values = 3 * data.times_s.size() * data.targets.size();
        arrays.points.reserve(data.targets.size());
        arrays.positions.reserve(values);
        if (any_velocity) arrays.velocities.reserve(values);
        std::vector<simulator_detail::Vec3> derived;
        for (const TargetData& target : data.targets) {
          PointTarget point{};
          point.target_id = static_cast<std::uint64_t>(target.value.id);
          point.fluctuation_model = static_cast<std::uint32_t>(target.value.fluctuation);
          point.state.effective_rcs_sqm = target.value.rcs_sqm;
          point.state.coefficient = target.value.coefficient;
          arrays.points.push_back(point);
          for (const simulator_detail::Vec3& row : target.position_m)
            arrays.positions.insert(arrays.positions.end(), row.begin(), row.end());
          if (!any_velocity) continue;
          // A list that mixes given and derived velocities passes them all, derived as the
          // scene derives them.
          const std::vector<simulator_detail::Vec3>* rows = &target.velocity_m_s;
          if (!every_velocity && rows->empty()) {
            if (!derive_velocities(data.times_s, target.position_m, derived))
              return invalid("a derived target velocity is not finite");
            rows = &derived;
          }
          for (const simulator_detail::Vec3& row : *rows)
            arrays.velocities.insert(arrays.velocities.end(), row.begin(), row.end());
        }
        arrays.targets = DwellTargets{
            name(kSceneModel),
            Epoch{},
            arrays.points,
            TrajectoryKnots{data.reference, arrays.times, arrays.positions, arrays.velocities}};
        update.targets = {&*arrays.targets, 1};
      }

      if (changes.chips) {
        arrays.chip_values.reserve(next.waveform.chips.size());
        for (const simulator_detail::Complex& chip : next.waveform.chips)
          arrays.chip_values.emplace_back(chip[0], chip[1]);
        arrays.chips = DwellChips{name(kWaveformModel), arrays.chip_values};
        update.chips = {&*arrays.chips, 1};
      }

      // Up to two motion entries in one update: the monostatic platform or the transmitter,
      // and the receiver; each entry's knots are flattened into its own arrays.
      std::size_t count = 0;
      const auto motion = [&](const TrajectoryData& path, std::string_view model) {
        Flattened& rows = arrays.flattened[count];
        rows.assign(path);
        arrays.motions[count++] = DwellMotion{name(model),
                                              MotionKnots{path.reference,
                                                          path.times_s,
                                                          rows.positions,
                                                          rows.velocities,
                                                          rows.attitudes}};
      };
      if (changes.platform) motion(next.platform.trajectory, kPlatformModel);
      if (changes.receiver_platform)
        motion(next.receiver_platform->trajectory, kReceiverPlatformModel);
      if (count) update.motions = {arrays.motions.data(), count};
      return success();
    }

    // Load the targets of `config` into the newly prepared pipeline `next`, built for them
    // with TargetsIn::arrays: a restage of its dwell at the epoch it was configured with. It
    // reads the test probe, a member in the test build only, so it is not static.
    // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
    Status load_targets(Session& next, const ConfigData& config) const noexcept {
      try {
        Changes changes;
        changes.targets = true;
        UpdateArrays arrays;
        DwellUpdate update;
        const Status status = update_of(config, std::nullopt, changes, arrays, update);
        if (!is_ok(status)) return status;
        if (probe.refuse_load && arrays.targets) arrays.targets->scene = name("no_scene");
        return next.restage(update);
      } catch (const std::bad_alloc&) {
        return failure(StatusCode::out_of_memory, "the Simulator is out of memory");
      } catch (...) {
        // Another failure to build the arrays (a std::length_error, say) is internal.
        return failure(StatusCode::internal, "the Simulator failed internally");
      }
    }

    // Where a pipeline built for `config` holds its targets: as arrays loaded after prepare
    // when the scene is in the trajectory form and the pipeline can restage (rearm_blocker),
    // otherwise in the tree.
    static TargetsIn targets_in(const ConfigData& config) noexcept {
      return targets_as_arrays(config) && rearm_blocker(config) == nullptr ? TargetsIn::arrays
                                                                           : TargetsIn::tree;
    }

    // Build, configure and prepare the pipeline of the dwell `identity` for `config`. The
    // previous pipeline is released once the new one is configured and its antenna tables are
    // loaded, before it is prepared. The targets go to the prepared pipeline as arrays with
    // one restage of its dwell when targets_in() says so. A refusal sets `refusal` (nothing
    // else changed, apart from that release), and `at_prepare` when given and the refusal came
    // from the new pipeline's prepare; anything else is a runtime failure.
    Status rebuild(const ConfigData& config,
                   const DwellIdentity& identity,
                   Epoch origin,
                   bool& refusal,
                   bool* at_prepare = nullptr,
                   bool setup = false) noexcept {
      refusal = true;
      if (at_prepare) *at_prepare = false;
      CURF_SIMULATOR_MARK(step);
      const TargetsIn where = targets_in(config);
      PipelineBuild build;
      Status status = build_pipeline(config, identity, build, error, where, setup);
      CURF_SIMULATOR_LAP(step, build_ms);
      if (!is_ok(status)) {
        refusal = status.code == StatusCode::invalid_argument;
        return status;
      }
      try {
        ComposerOptions options;
        options.builtins = register_builtins;
        // An in-place waveform update carries up to capacity.max_chips chips as parameters,
        // three nodes a chip (the pair and its two numbers), and an in-place timing update up
        // to capacity.max_pulses listed transmission IDs and as many PRIs, one node each,
        // whatever this dwell's code and pulse count are.
        const auto reserved_chips =
            static_cast<std::size_t>(std::max<std::int64_t>(config.capacity.max_chips, 0));
        const auto reserved_pulses =
            static_cast<std::size_t>(std::max<std::int64_t>(config.capacity.max_pulses, 0));
        options.config.max_nodes = std::max<std::size_t>(
            options.config.max_nodes,
            2 * build.nodes + 1024 + 3 * reserved_chips + 2 * reserved_pulses);
        options.maximum_models = std::max<std::size_t>(options.maximum_models, build.models + 16);
        auto next = std::make_unique<Session>(options);
        CURF_SIMULATOR_LAP(step, session_ms);
        const Params pipeline = build.pipeline.view();
        CURF_SIMULATOR_LAP(step, view_ms);
        status = next->configure(pipeline, error);
        CURF_SIMULATOR_LAP(step, configure_ms);
        if (!is_ok(status)) {
          note(error, status);
          refusal = configure_refusal(next->failure_origin(), status.code);
          // A content model's refusal names the typed part that sets its params.
          if (const std::optional<std::string> typed =
                  typed_pipeline_path(error.path, config, error.message))
            std::snprintf(error.path, sizeof(error.path), "%s", typed->c_str());
          return stable(status, "the pipeline refused the configuration");
        }
        // A table antenna's grid goes to its model as arrays. The typed checks hold what
        // the model checks, so a refusal here is one of the configuration.
        for (const auto& [name, pattern] :
             {std::pair<std::string_view, const PatternData*>{"tx_antenna",
                                                              &config.antenna.transmit},
              std::pair<std::string_view, const PatternData*>{"rx_antenna",
                                                              &config.antenna.receive}}) {
          if (pattern->value.type != sim::AntennaType::table) continue;
          status = next->load_antenna_table(
              {name.data(), name.size()},
              {pattern->azimuth_rad, pattern->elevation_rad, *pattern->field_h, *pattern->field_v});
          if (!is_ok(status)) {
            note(error, status);
            refusal = status.code == StatusCode::invalid_argument;
            return stable(status, "the pipeline refused the configuration");
          }
        }
        CURF_SIMULATOR_LAP(step, tables_ms);
        // From here on the old pipeline is gone.
        release_session();
        CURF_SIMULATOR_LAP(step, release_ms);
        RunContextOwner run;
        status = RunContextOwner::from_params(run_context_tree(origin).view(), run, error);
        CURF_SIMULATOR_LAP(step, context_ms);
        if (!is_ok(status)) {
          note(error, status);
          refusal = false;
          return stable(status, failure_message(status.code));
        }
        status = next->set_consumer_streams({&stream, 1});
        RunContext view{};
        if (is_ok(status)) status = run.context(view);
        if (is_ok(status)) status = next->prepare(view, run.owner(), error);
        if (is_ok(status))
          status = next->output_endpoint(name(kReceiveStage),
                                         name(kSignalPort),
                                         signal_node,
                                         signal_port);
        if (is_ok(status))
          status =
              next->output_endpoint(name(kScheduleStage), name(kPulsePort), pulse_node, pulse_port);
        CURF_SIMULATOR_LAP(step, prepare_ms);
        if (!is_ok(status)) {
          note(error, status);
          refusal = prepare_refusal(status.code);
          if (at_prepare) *at_prepare = refusal;
          // The meshes declare their device storage (tracer, tiles, path slots) to the memory
          // planner, which refuses a budget it does not fit at "$.execution". The refusal names
          // the device budget only when the planner's report says the device pool is short;
          // other budgets and limits keep the planner's path and message.
          PlanReport report{};
          const bool device_short =
              refusal && status.code == StatusCode::work_limit && !config.meshes.empty() &&
              std::string_view(error.path) == "$.execution" && is_ok(next->plan_report(report)) &&
              report.failure_resource == PlanResource::device;
          if (device_short)
            describe(error,
                     "advanced.device_memory_budget_bytes",
                     "the pipeline's memory plan does not fit the device budget (the meshes' "
                     "tracer, tiles and path slots count against it)");
          (void)next->close();
          (void)run.drain();
          return stable(status,
                        refusal ? "the pipeline does not fit its budgets or plan"
                                : failure_message(status.code));
        }
        if (where == TargetsIn::arrays) {
          status = load_targets(*next, config);
          CURF_SIMULATOR_LAP(step, load_ms);
          if (!is_ok(status)) {
            note(error, status);
            refusal = rearm_refusal(status.code);
            (void)next->close();
            (void)run.drain();
            return stable(
                status,
                refusal ? "the pipeline refused the targets" : failure_message(status.code));
          }
        }
        session = std::move(next);
        context = std::move(run);
        fresh = true;
        prepared = identity;
        refusal = false;
        return success();
      } catch (const std::bad_alloc&) {
        refusal = false;
        describe(error, "", "out of memory");
        return failure(StatusCode::out_of_memory, "the Simulator is out of memory");
      } catch (...) {
        // Any other exception (a std::length_error, say) is internal, not a refusal.
        refusal = false;
        describe(error, "", "the Simulator failed internally");
        return failure(StatusCode::internal, "the Simulator failed internally");
      }
    }

    static Changes rebuild_because(const char* reason) noexcept {
      Changes changes;
      changes.reason = reason;
      return changes;
    }

    // How `next` applies to the prepared pipeline for the dwell `identity`. Each reason is a
    // static string from a fixed set, which last_dwell() reports.
    Changes classify(const ConfigData& next, const DwellIdentity& identity) const noexcept {
      if (!session) return rebuild_because("no prepared pipeline (a refusal released it)");
      if (probe.force_rebuild) return rebuild_because("rebuilds forced by the test probe");
      // The pipeline as built runs its first dwell when nothing changes.
      if (fresh && !pending() && identity.epoch.gps_ns == prepared.epoch.gps_ns) {
        Changes changes;
        changes.route = Route::prepared;
        return changes;
      }
      // A pipeline that cannot run a second dwell (nor restage its first) is built for every
      // dwell's identity; this follows from the configuration, never from a re-arm that was
      // tried and refused.
      if (const char* blocker = probe.cannot_rearm
                                    ? "the test probe marked the pipeline as unable to re-arm"
                                    : rearm_blocker(current))
        return rebuild_because(blocker);
      if (fresh) {
        // A change to the first dwell goes in with a restage of that dwell, which keeps the
        // collection ID and transmission IDs the pipeline was built with, so a pending
        // collection_id needs a pipeline built with it.
        if (identity.collection_id != prepared.collection_id ||
            identity.id_offset != prepared.id_offset)
          return rebuild_because("timing.collection_id changed before the first dwell");
        if (identity.epoch.gps_ns != prepared.epoch.gps_ns &&
            (motion_clocks(current) || motion_clocks(next)))
          return rebuild_because(
              "the first dwell starts away from setup()'s epoch with motion clocks pinned there");
      }
      Changes changes;
      changes.route = Route::in_place;
      const bool clutter = current.clutter.has_value();
      // The PRF or PRI pattern, the jitter, the range gate start, the pulse count within
      // capacity.max_pulses and the transmission IDs are the timeline's, which takes them in
      // place for generated timing without history pulses; anything else in the timing
      // rebuilds.
      if (!same(next.timing, current.timing)) {
        const Timing &t = next.timing.value, &c = current.timing.value;
        if (t.samples != c.samples || !same(t.sample_rate_hz, c.sample_rate_hz))
          return rebuild_because("the samples or sample rate changed");
        if (t.history_pulses != c.history_pulses)
          return rebuild_because("timing.history_pulses changed");
        if (c.history_pulses > 0) return rebuild_because("the timing changed with history pulses");
        if (t.first_window != c.first_window) return rebuild_because("timing.first_window changed");
        if (!next.timing.pulse_times_s.empty() || !current.timing.pulse_times_s.empty())
          return rebuild_because("the timing changed with explicit pulse times");
        if (next.capacity.max_pulses != current.capacity.max_pulses)
          return rebuild_because("timing.pulses exceeded capacity.max_pulses");
        // The phase error's table is keyed by the configured IDs, one phase per pulse.
        if (next.receiver.value.phase_error &&
            (t.pulses != c.pulses ||
             next.timing.transmission_ids != current.timing.transmission_ids))
          return rebuild_because(
              "the pulse count or transmission IDs changed with a receiver phase error");
        // Land clutter keeps the range gate it was prepared for.
        if (clutter && !same(t.sample_delay_s, c.sample_delay_s))
          return rebuild_because("timing.sample_delay_s changed with land clutter");
        changes.timing = true;
      }
      // A receiver gain alone is replaced in place; any other receiver change rebuilds.
      if (!same(next.receiver, current.receiver)) {
        if (!same_but_gain(next.receiver, current.receiver))
          return rebuild_because("the receiver changed");
        changes.gain = true;
      }
      // Every antenna change rebuilds (update_antenna): the patterns, the receive array (the
      // channel count sizes the pipeline's buffers and work limits) and the receive reference.
      if (!same(next.antenna.transmit, current.antenna.transmit) ||
          !same(next.antenna.receive, current.antenna.receive))
        return rebuild_because("the antenna patterns changed");
      if (!same_array(next.antenna, current.antenna))
        return rebuild_because("the receive array changed");
      if (!same(next.antenna.nominal_rx_jones, current.antenna.nominal_rx_jones))
        return rebuild_because("antenna.nominal_rx_jones changed");
      // A side's beam turns its pattern's mounting, which the antenna replaces in place.
      changes.transmit_beam =
          beam_read(next.antenna.transmit) && !same(next.transmit_beam, current.transmit_beam);
      changes.receive_beam =
          beam_read(next.antenna.receive) && !same(next.receive_beam, current.receive_beam);
      if (next.scene.max_targets != current.scene.max_targets ||
          next.scene.max_knots != current.scene.max_knots)
        return rebuild_because("a scene capacity was raised");
      // The carrier, peak power and transmit loss are the timeline's, which takes them in
      // place. The waveform model takes its family's other fields in place, the code
      // included, as long as its tables keep their size: a code within capacity.max_chips
      // (raised by fit_capacity, which then rebuilds) and a stepped-FM pulse of the same step
      // count. New chips of the same count, every other field equal, are replaced as chips
      // (DwellChips), which builds no parameters.
      const sim::Waveform &w = next.waveform.value, &c = current.waveform.value;
      if (w.family != c.family) return rebuild_because("waveform.family changed");
      if (w.family == sim::WaveformFamily::stepped_fm && w.num_steps != c.num_steps)
        return rebuild_because("waveform.num_steps changed");
      if (next.capacity.max_chips != current.capacity.max_chips)
        return rebuild_because("the code length exceeded capacity.max_chips");
      changes.transmit = !same_transmit(next.waveform, current.waveform);
      const bool chips = !same(next.waveform.chips, current.waveform.chips);
      if (!same_form_but_chips(next.waveform, current.waveform) ||
          (chips && next.waveform.chips.size() != current.waveform.chips.size()))
        changes.waveform = true;
      else
        changes.chips = chips;
      // Land clutter keeps the carrier and the waveform support and bandwidth it was prepared
      // for (its patch lattice and tables follow them).
      if (clutter && !same(w.carrier_hz, c.carrier_hz))
        return rebuild_because("waveform.carrier_hz changed with land clutter");
      if (clutter && changes.waveform)
        return rebuild_because("the waveform changed with land clutter");
      // A platform's motion model is a model of its own type: knots that replace it (or none)
      // need a new pipeline.
      if (next.platform.motion != current.platform.motion ||
          (next.receiver_platform && current.receiver_platform &&
           next.receiver_platform->motion != current.receiver_platform->motion))
        return rebuild_because("a platform's motion model was replaced by its trajectory");
      // Replacing plain targets in place would drop their bodies, and the trajectory targets
      // of a plain scene ride sampled bodies: any target update of a plain scene, or one that
      // switches the scene's form, is built anew.
      if (pending_targets && (plain_scene(next) || plain_scene(current)))
        return rebuild_because("the target update has or replaces plain targets");
      const TrajectoryData &platform = next.platform.trajectory,
                           &applied = current.platform.trajectory;
      if (pending_platform && !same(platform, applied)) {
        if (platform.times_s.empty() || applied.times_s.empty())
          return rebuild_because(current.receiver_platform
                                     ? "the transmitter platform gained or lost its trajectory"
                                     : "the platform gained or lost its trajectory");
        changes.platform = true;
      }
      // The receiver's model is receiver_platform, under the same conditions.
      if (pending_receiver_platform && next.receiver_platform && current.receiver_platform &&
          !same(next.receiver_platform->trajectory, current.receiver_platform->trajectory)) {
        if (next.receiver_platform->trajectory.times_s.empty() ||
            current.receiver_platform->trajectory.times_s.empty())
          return rebuild_because("the receiver platform gained or lost its trajectory");
        changes.receiver_platform = true;
      }
      if (pending_targets) {
        try {
          if (!same(forward_scatter(next.targets), forward_scatter(current.targets)))
            return rebuild_because("the forward-scatter targets changed");
        } catch (const std::bad_alloc&) {
          return rebuild_because("out of memory comparing the forward-scatter targets");
        }
        changes.targets = true;
      }
      changes.restage = fresh;
      return changes;
    }

    // Apply `changes` to the prepared pipeline `session` for the dwell `identity`: one re-arm,
    // or one restage of the dwell the pipeline was built for.
    static Status rearm(Session& session,
                        const ConfigData& next,
                        const DwellIdentity& identity,
                        const Changes& changes) {
      UpdateArrays arrays;
      DwellUpdate update;
      const Status status = update_of(next, identity.epoch, changes, arrays, update, identity);
      if (!is_ok(status)) return status;
      return changes.restage ? session.restage(update) : session.rearm(update);
    }

    // Apply `next` to the pipeline for the dwell `identity`: as prepared, in place, or by a
    // rebuild. A refusal sets `refusal`; anything else that fails is a runtime failure. A
    // rebuild that raised the chip capacity above the code's length and is refused with
    // work_limit at the new pipeline's prepare (where the memory plan counts the chip table) is
    // tried once more with the capacity at the code's own length, as the output buffer's
    // reservation falls back to the dwell's size; `next` then keeps that capacity.
    Status apply(ConfigData& next,
                 const DwellIdentity& identity,
                 bool& refusal,
                 Route& route,
                 const char*& reason) {
      refusal = false;
#if defined(CURF_SIMULATOR_TEST_HOOKS)
      rearm_refusal_message.clear();
#endif
      if (probe.throw_update) throw std::runtime_error("the test probe threw");
      Changes changes = classify(next, identity);
      reason = changes.reason;
      if (changes.route == Route::in_place) {
        CURF_SIMULATOR_MARK(step);
        const Status status = probe.refuse_rearm ? unsupported("the test probe refused the re-arm")
                                                 : rearm(*session, next, identity, changes);
        CURF_SIMULATOR_LAP(step, rearm_ms);
        if (is_ok(status)) {
          route = Route::in_place;
          return status;
        }
        if (!rearm_refusal(status.code)) {
          describe(error, "", status.message);
          return stable(status, failure_message(status.code));
        }
        // The re-arm changed nothing; a pipeline built for the dwell may take it (or refuses
        // it, and execute() returns that refusal). Either way this happens once per call.
        reason = "the pipeline refused the in-place update";
#if defined(CURF_SIMULATOR_TEST_HOOKS)
        rearm_refusal_message = status.message ? status.message : "";
#endif
        changes.route = Route::rebuilt;
      }
      route = changes.route;
      if (changes.route == Route::prepared) return success();
      bool at_prepare = false;
      Status status = rebuild(next, identity, current.epoch, refusal, &at_prepare);
      const std::int64_t length = next.mode == Mode::fmcw ? 0 : code_length(next.waveform);
      if (!is_ok(status) && refusal && at_prepare && status.code == StatusCode::work_limit &&
          next.capacity.max_chips > length && length > current.capacity.max_chips) {
        next.capacity.max_chips = length;
        status = rebuild(next, identity, current.epoch, refusal);
      }
      return status;
    }

    // Where the next dwell of `bytes` goes. The library's buffer, when it must grow, is sized
    // for `reserve` bytes (a dwell of setup()'s capacity.max_pulses pulses) when that is more
    // and the device can hold it, so a later dwell within that capacity does not allocate;
    // otherwise for `bytes`.
    Status destination(std::size_t bytes, std::size_t reserve, void*& data) noexcept {
      if (storage.data) {
        data = storage.data;
        return success();
      }
      if (device_capacity < bytes) {
        if (device_buffer) (void)cudaFree(device_buffer);
        device_buffer = nullptr;
        device_capacity = 0;
        // The reservation is best-effort: when the device cannot hold it, the buffer holds
        // this dwell, and a longer dwell later allocates again. Only a failure at the dwell's
        // own size is one.
        std::size_t size = std::max(bytes, reserve);
        const cudaError_t pending = cudaPeekAtLastError();
        cudaError_t result = cudaMalloc(&device_buffer, size);
        if (result != cudaSuccess && size > bytes) {
          clear_own_error(pending);
          size = bytes;
          result = cudaMalloc(&device_buffer, size);
        }
        if (result != cudaSuccess) {
          device_buffer = nullptr;
          describe(error, "", cudaGetErrorString(result));
          return cuda_status(result);
        }
        device_capacity = size;
      }
      data = device_buffer;
      return success();
    }

    // One completed block, the `index`-th of the dwell: copy its receive IQ into the dwell
    // buffer at its window offset (per channel), read its pulse times, transmit rows and phase
    // centers and check its transmission IDs against the dwell identity. It knows the pulse
    // range [first, first + windows) it completes, from the dwell's shape (`shape`).
    Status gather(const CompletedBlock& frame,
                  std::size_t index,
                  Epoch start,
                  void* data,
                  std::int64_t& gathered) noexcept {
      if (probe.fail_block >= 0 && static_cast<std::size_t>(probe.fail_block) == index) {
        describe(error, "", "the test probe failed this block");
        return failure(StatusCode::internal, "the test probe failed this block");
      }
      const BlockHeader header = frame.header();
      const std::int64_t pulses = shape.windows;
      const std::int64_t samples = shape.samples;
      const std::int64_t channels = shape.channels;
      const std::int64_t first = header.window_begin - shape.first_window;
      const std::int64_t windows = header.window_count;
      if (first < 0 || windows < 1 || first > pulses - windows)
        return failure(StatusCode::internal, "a block lies outside the dwell");

      OutputLease lease;
      Status status = frame.output(signal_node, signal_port, lease);
      if (!is_ok(status)) return status;
      const MessageView view = lease.view();
      if (view.bytes != sizeof(SignalBlock) || !view.data)
        return failure(StatusCode::internal, "receive.signal is not a SignalBlock");
      const SignalBlock& block = *static_cast<const SignalBlock*>(view.data);
      if (block.header.dtype != DType::c64 || block.data.dtype != DType::c64 ||
          block.header.n_ch != channels || block.header.n_win != windows ||
          block.header.n_samp != samples)
        return failure(StatusCode::internal, "receive.signal has an unexpected shape");
      status = lease.wait_ready(stream);
      if (!is_ok(status)) return status;
      const std::size_t row = static_cast<std::size_t>(samples) * 8;
      for (std::int64_t channel = 0; channel < channels; ++channel) {
        auto* target = static_cast<unsigned char*>(data) +
                       static_cast<std::size_t>(channel * pulses + first) * row;
        const auto* source = static_cast<const unsigned char*>(block.data.data) +
                             static_cast<std::size_t>(channel * windows) * row;
        const cudaError_t result = cudaMemcpyAsync(target,
                                                   source,
                                                   static_cast<std::size_t>(windows) * row,
                                                   cudaMemcpyDefault,
                                                   stream.handle());
        if (result != cudaSuccess) {
          // Copies already queued read the block: they finish before the lease goes.
          (void)stream.synchronize();
          return cuda_status(result);
        }
      }
      status = lease.record_use(stream);
      if (!is_ok(status)) {
        (void)stream.synchronize();
        return status;
      }
      noise_power = block.header.noise_power;
      axis0 = block.header.axis0;
      axis_step = block.header.axis_step;
      lease.reset();

      // Each window's transmit time: the row of its nominal transmission, whose ID must be
      // the one the dwell identity gives that pulse.
      OutputLease pulse;
      status = frame.output(pulse_node, pulse_port, pulse);
      if (!is_ok(status)) return status;
      if (pulse.view().bytes != sizeof(PulseBlock) || pulse.view().data == nullptr)
        return failure(StatusCode::internal, "schedule.pulse is not a PulseBlock");
      const PulseBlock& rows = *static_cast<const PulseBlock*>(pulse.view().data);
      const auto* ids = static_cast<const std::int64_t*>(rows.tx.transmission_id.data);
      const auto* times = static_cast<const double*>(rows.tx.TxTime.data);
      const auto* nominal = static_cast<const std::int64_t*>(rows.windows.NominalTx.data);
      // The sweep law and transmit antenna of each transmission (pulse_info()).
      const auto* laws = static_cast<const std::uint32_t*>(rows.tx.waveform_id.data);
      const auto* antennas = static_cast<const std::uint32_t*>(rows.tx.tx_config_id.data);
      // Without a receive array (every SAR dwell) the receive channel's phase center is the
      // window's RcvPos, and TxPos already holds the transmit antenna's.
      const auto* transmit = static_cast<const double*>(rows.tx.TxPos.data);
      const auto* receive = static_cast<const double*>(rows.windows.RcvPos.data);
      if (!ids || !times || !nominal || !transmit || !receive || !laws || !antennas)
        return failure(StatusCode::internal, "schedule.pulse lacks its transmit rows");
      const double offset_s = static_cast<double>(header.epoch.gps_ns - start.gps_ns) * 1e-9;
      std::int32_t hint = 0;
      // DDM uses the TX-zero emission as the receive window's nominal source.
      const std::int64_t tx_per_ramp = transmitters_per_ramp(rows);
      for (std::int64_t window = 0; window < windows; ++window) {
        const auto pulse_index = static_cast<std::size_t>(first + window);
        if (nominal[window] != window_ids[pulse_index] * tx_per_ramp)
          return failure(StatusCode::internal,
                         "a pulse's transmission ID differs from the dwell identity");
        // Rows usually follow the windows, so try the row after the last match first.
        std::int32_t found = -1;
        if (hint < rows.tx.count && ids[hint] == nominal[window]) found = hint;
        for (std::int32_t r = 0; r < rows.tx.count && found < 0; ++r)
          if (ids[r] == nominal[window]) found = r;
        if (found < 0) return failure(StatusCode::internal, "a window's transmission is absent");
        hint = found + 1;
        const double time_s = times[found];
        pulse_times[pulse_index] = header.epoch.gps_ns == start.gps_ns ? time_s : offset_s + time_s;
        pulse_infos[pulse_index] = {ids[found], laws[found], antennas[found]};
        const auto row = static_cast<std::size_t>(found) * 3,
                   column = static_cast<std::size_t>(window) * 3;
        transmit_positions[pulse_index] = {transmit[row], transmit[row + 1], transmit[row + 2]};
        receive_positions[pulse_index] = {receive[column],
                                          receive[column + 1],
                                          receive[column + 2]};
      }
#if defined(CURF_SIMULATOR_TEST_HOOKS)
      if (probe.record_ids) {
        try {
          listed_ids.insert(listed_ids.end(), ids, ids + rows.tx.count);
        } catch (const std::bad_alloc&) {
          return failure(StatusCode::out_of_memory, "the Simulator is out of memory");
        }
      }
#endif
      pulse.reset();
      gathered += windows;
      return success();
    }

    // Push every block of the prepared dwell, gather each completed one, and
    // wait once for the copies.
    Status run_dwell(Epoch start, void* data) noexcept {
      const std::size_t blocks = session->block_count();
      std::size_t next = 0, completed = 0;
      std::int64_t gathered = 0;
      int idle = 0;
      while (completed < blocks) {
        bool progressed = false;
        while (next < blocks) {
          BlockHeader header{};
          Status status = session->block_at(next, header);
          if (!is_ok(status)) return status;
          const StepResult pushed = session->push(header);
          if (pushed.state == StepState::back_pressure) break;
          if (pushed.state == StepState::failed) return pushed.status;
          if (next++ == 0 && probe.during_dwell) probe.during_dwell(probe.context);
          progressed = true;
        }
        const StepResult stepped = session->step();
        if (stepped.state == StepState::failed) return stepped.status;
        for (;;) {
          CompletedBlock frame;
          const Status status = session->pull(frame);
          if (status.code == StatusCode::work_limit) break;
          if (!is_ok(status)) return status;
          const Status gathered_status = gather(frame, completed, start, data, gathered);
          if (!is_ok(gathered_status)) return gathered_status;
          ++completed;
          progressed = true;
        }
        // A Session that fails reports it from push, step or pull above, which ends the loop;
        // otherwise every pushed block completes, however long the device takes.
        idle = progressed ? 0 : std::min(idle + 1, 64);
        if (idle) idle_wait(idle);
      }
      const Status status = stream.synchronize();
      if (!is_ok(status)) return status;
      if (gathered != shape.windows)
        return failure(StatusCode::internal, "the blocks did not cover the dwell");
      return success();
    }

    Status execute(std::optional<Epoch> requested) noexcept {
#if defined(CURF_SIMULATOR_TEST_HOOKS)
      profile = {};
#endif
      CURF_SIMULATOR_MARK(entry);
      CURF_SIMULATOR_MARK(step);
      Status status = usable();
      if (!is_ok(status)) return status;
      const DeviceGuard device;
      status = device.check(error);
      if (!is_ok(status)) return status;
      take_pending_error();
      try {
        ConfigData next = next_config();
        CURF_SIMULATOR_LAP(step, config_ms);
        status = check_combination(next, error, &clutter_verdict);
        if (!is_ok(status)) {
          name_beam_call(error);
          return status;
        }
        DwellTiming timing;
        status = dwell_timing(next, next.timing, timing);
        if (!is_ok(status)) {
          describe(error, "timing", status.message);
          return status;
        }
        Epoch start{};
        if (requested) {
          start = *requested;
          Epoch earliest{};
          if (has_dwell && (!default_start(earliest) || start.gps_ns < earliest.gps_ns)) {
            describe(error, "start", "the dwell would start before the last dwell ends");
            return invalid("dwells may not overlap");
          }
        } else if (!default_start(start)) {
          describe(error, "start", "the next dwell would leave the Epoch range");
          return invalid("the next dwell would leave the Epoch range");
        }
        if (start.gps_ns < 0 || start.gps_ns > kInt64Max - timing.end_ns) {
          describe(error, "start", "the dwell would leave the Epoch range");
          return invalid("the dwell would leave the Epoch range");
        }
        const DwellIdentity identity{start,
                                     dwell == 0 ? next.timing.value.collection_id : collection,
                                     id_offset,
                                     dwell == 0 ? start : first_start};
        const char* identity_path = "";
        status = check_identity(next, timing, identity, identity_path);
        if (!is_ok(status)) {
          describe(error, identity_path, status.message);
          return status;
        }
        if (!probe.skip_coverage) {
          status = check_coverage(next, start, timing, error);
          if (!is_ok(status)) return status;
          status = check_prepare_coverage(next, start, timing, error);
          if (!is_ok(status)) return status;
        }
        status = check_motion_poses(next, identity, timing, error);
        if (!is_ok(status)) return status;
        status = check_clutter_turning(next, identity, error, &clutter_verdict);
        if (!is_ok(status)) return status;
        // The pipeline certifies a frequency-domain dwell's geometry while it runs; the same
        // certification here makes a geometry it would refuse a refusal.
        if (frequency_domain(next)) {
          status = check_fd_geometry(next, identity, error);
          if (!is_ok(status)) return status;
        }
        // The complex-scene mechanisms check their tiles' geometry every block; the same check
        // here makes a geometry they would refuse a refusal.
        status = check_mesh_geometry(next, identity, error);
        if (!is_ok(status)) return status;
        const DwellShape next_shape = dwell_shape(next, identity);
        std::size_t bytes = 0;
        if (!dwell_bytes(next_shape, bytes)) {
          describe(error, "timing", "the dwell's size in bytes overflows");
          return work_limit("the dwell is too large");
        }
        if (storage.data && storage.bytes < bytes) {
          describe(error, "storage", "the caller storage is smaller than the dwell");
          return invalid("the output storage is too small");
        }
        // The library's buffers hold a dwell of setup()'s capacity.max_pulses pulses, not of a
        // capacity raised since: a longer dwell gets a buffer of its own size.
        std::size_t reserve = bytes;
        DwellShape reserve_shape = next_shape;
        reserve_shape.windows = std::max(reserve_pulses, next_shape.windows);
        if (!dwell_bytes(reserve_shape, reserve)) reserve = bytes;
        CURF_SIMULATOR_LAP(step, checks_ms);

        bool refusal = false;
        Route route = Route::prepared;
        const char* reason = "";
        status = apply(next, identity, refusal, route, reason);
        CURF_SIMULATOR_LAP(step, apply_ms);
        if (!is_ok(status)) return refusal ? status : fail(status);

        current = std::move(next);
        clear_pending();
        output_valid = host_copied = false;
        void* data = nullptr;
        status = destination(bytes, reserve, data);
        if (!is_ok(status)) return fail(status);
        host_reserve = reserve;
        shape = next_shape;
        const auto windows = static_cast<std::size_t>(shape.windows);
        pulse_times.assign(windows, 0.0);
        pulse_infos.assign(windows, PulseInfo{});
        transmit_positions.assign(windows, Vec3{});
        receive_positions.assign(windows, Vec3{});
        receive_ids(current, identity.id_offset, window_ids);
#if defined(CURF_SIMULATOR_TEST_HOOKS)
        listed_ids.clear();
#endif
        fresh = false;
        CURF_SIMULATOR_LAP(step, output_ms);
        status = run_dwell(start, data);
        CURF_SIMULATOR_LAP(step, dwell_ms);
        if (!is_ok(status)) return fail(status);

        output.data = data;
        output.device = storage.data ? storage.device : Device::cuda;
        output.channels = shape.channels;
        output.pulses = shape.windows;
        output.samples = shape.samples;
        output.bytes = bytes;
        output_valid = true;
        has_dwell = true;
        if (dwell == 0) first_start = start;
        last_start = start;
        last_duration_ns = timing.end_ns;
        last_route = route;
        last_reason = route == Route::rebuilt ? reason : "";
        CURF_SIMULATOR_LAP(entry, execute_ms);
#if defined(CURF_SIMULATOR_TEST_HOOKS)
        keep_record(identity);
#endif
        // Nothing after the dwell allocates or throws.
        const DwellIdentity after = following(identity, timing);
        id_offset = after.id_offset;
        collection = after.collection_id;
        ++dwell;
        error = {};
        return success();
      } catch (const std::bad_alloc&) {
        describe(error, "", "out of memory");
        return fail(failure(StatusCode::out_of_memory, "the Simulator is out of memory"));
      } catch (...) {
        // Any other exception (a std::length_error, say) is internal: the call is noexcept,
        // and the state may be partly replaced, so the Simulator stays broken.
        describe(error, "", "the Simulator failed internally");
        return fail(failure(StatusCode::internal, "the Simulator failed internally"));
      }
    }

    // A rule refused a beam that the one-argument update_beam set: name its field as that
    // call names it ("beam.elevation_rad" for "beam.transmit.elevation_rad").
    void name_beam_call(config::Error& refused) const noexcept {
      for (const auto& [prefix, both] :
           {std::pair<std::string_view, bool>{"beam.transmit.", transmit_beam_both},
            std::pair<std::string_view, bool>{"beam.receive.", receive_beam_both}}) {
        const std::string_view path(refused.path);
        if (!both || !path.starts_with(prefix)) continue;
        char field[sizeof(refused.path)];
        std::snprintf(field, sizeof(field), "beam.%s", refused.path + prefix.size());
        std::snprintf(refused.path, sizeof(refused.path), "%s", field);
        return;
      }
    }

    // Check and copy `config` and prepare its pipeline; only then replace the state.
    Status setup(const SimulatorConfig& config) noexcept {
      const DeviceGuard device;
      error = {};
      Status status = device.check(error);
      if (!is_ok(status)) return status;
      take_pending_error();
      try {
        ConfigData data;
        status = own_config(config, data, error);
        if (!is_ok(status)) return status;
        fit_capacity(data);
        status = check_combination(data, error, &clutter_verdict);
        if (!is_ok(status)) return status;
        DwellTiming timing;
        status = dwell_timing(data, data.timing, timing);
        if (!is_ok(status)) {
          describe(error, "timing", status.message);
          return status;
        }
        const DwellIdentity identity{data.epoch, data.timing.value.collection_id, 0, data.epoch};
        const char* identity_path = "";
        status = check_identity(data, timing, identity, identity_path);
        if (!is_ok(status)) {
          describe(error, identity_path, status.message);
          return status;
        }
        status = check_clutter_turning(data, identity, error, &clutter_verdict);
        if (!is_ok(status)) return status;
        // What the pipeline queries when it is prepared must cover the first dwell at setup()
        // already: the terrain clutter's automatic patch spacing and visibility interval read
        // the platform's pose at every planned transmission; the SBR mechanisms of a mesh with
        // method sbr and of mesh_scene discover their paths from the platform's and the meshes'
        // poses (every trajectory is checked for those); the wakes read their vessels' tracks
        // and a seakeeping model its base over its response table (only those motion models are
        // checked, check_prepare_coverage). With targets in the config the first dwell is
        // complete at setup(), so setup() also runs execute()'s coverage checks
        // (check_coverage, check_prepare_coverage), motion poses and frequency-domain and mesh
        // geometry for the dwell at config.epoch; not the Epoch range of the dwell's end, which
        // execute() still checks. Without them an update may still follow, so knots that do not
        // cover the dwell yet are taken, as before.
        const bool given_targets = config.targets.has_value();
        const bool terrain_queries =
            data.terrain && (!data.terrain->value.clutter.patch_spacing_m ||
                             !data.terrain->value.clutter.visibility_interval_ns);
        const bool sbr_queries =
            data.mesh_scene ||
            std::any_of(data.meshes.begin(), data.meshes.end(), [](const MeshData& mesh) {
              return mesh.value.scattering.method == MeshMethod::sbr ||
                     mesh.value.scattering.method == MeshMethod::table;
            });
        if (given_targets || terrain_queries || sbr_queries) {
          status = check_coverage(data, data.epoch, timing, error);
          if (!is_ok(status)) return status;
        }
        status = check_prepare_coverage(data, data.epoch, timing, error);
        if (!is_ok(status)) return status;
        if (given_targets) {
          status = check_motion_poses(data, identity, timing, error);
          if (!is_ok(status)) return status;
          if (frequency_domain(data)) {
            status = check_fd_geometry(data, identity, error);
            if (!is_ok(status)) return status;
          }
          status = check_mesh_geometry(data, identity, error);
          if (!is_ok(status)) return status;
        }
        std::size_t bytes = 0;
        if (!dwell_bytes(dwell_shape(data, identity), bytes)) {
          describe(error, "timing", "the dwell's size in bytes overflows");
          return work_limit("the dwell is too large");
        }
        if (!stream.valid()) {
          status = Stream::create(0, stream);
          if (!is_ok(status)) {
            describe(error, "", "the consumer stream could not be created");
            return stable(status, failure_message(status.code));
          }
        }
        bool refusal = false;
        // setup()'s build also runs the scenario's plausibility checks (warnings, and the
        // refusal of a target on the radar); execute()'s rebuilds do not.
        status = rebuild(data, identity, data.epoch, refusal, nullptr, /*setup=*/true);
        if (!is_ok(status)) return refusal ? status : fail(status);

        current = std::move(data);
        reserve_pulses = current.capacity.max_pulses;
        host_reserve = 0;
        clear_pending();
        state = State::ready;
        broken_code = StatusCode::ok;
        broken_message = "";
        broken_error = {};
        dwell = 0;
        has_dwell = false;
        id_offset = 0;
        collection = current.timing.value.collection_id;
        storage = {};
        output_valid = host_copied = false;
        output = {};
        pulse_times.clear();
        pulse_infos.clear();
        transmit_positions.clear();
        receive_positions.clear();
        last_route = Route::prepared;
        last_reason = "";
#if defined(CURF_SIMULATOR_TEST_HOOKS)
        record = {};
        probe = {};
#endif
        error = {};
        return success();
      } catch (const std::bad_alloc&) {
        describe(error, "", "out of memory");
        return fail(failure(StatusCode::out_of_memory, "the Simulator is out of memory"));
      } catch (...) {
        // Any other exception (a std::length_error, say) is internal: the call is noexcept,
        // and the state may be partly replaced, so the Simulator stays broken.
        describe(error, "", "the Simulator failed internally");
        return fail(failure(StatusCode::internal, "the Simulator failed internally"));
      }
    }

#if defined(CURF_SIMULATOR_TEST_HOOKS)
    // The test record of the dwell that just ran, from its route and reason (last_route and
    // last_reason, which last_dwell() reports); a failed allocation clears it and changes
    // nothing else.
    void keep_record(const DwellIdentity& identity) noexcept {
      try {
        record.route = last_route;
        record.reason = last_route != Route::rebuilt ? std::string()
                        : rearm_refusal_message.empty()
                            ? std::string(last_reason)
                            : std::string(last_reason) + ": " + rearm_refusal_message;
        record.collection_id = identity.collection_id;
        record.id_offset = identity.id_offset;
        record.window_ids = window_ids;
        std::sort(listed_ids.begin(), listed_ids.end());
        listed_ids.erase(std::unique(listed_ids.begin(), listed_ids.end()), listed_ids.end());
        record.transmission_ids = listed_ids;
        record.profile = profile;
      } catch (const std::bad_alloc&) {
        record = {};
      }
      rearm_refusal_message.clear();
    }
#endif

    // Check and copy one part with `own`, then make it the pending one.
    template <class Data, class Own>
    Status pend(std::optional<Data>& slot, Own&& own) noexcept {
      Status status = usable();
      if (!is_ok(status)) return status;
      try {
        Data data;
        status = own(data);
        if (!is_ok(status)) return status;
        slot = std::move(data);
        return success();
      } catch (const std::bad_alloc&) {
        describe(error, "", "out of memory");
        return failure(StatusCode::out_of_memory, "the Simulator is out of memory");
      } catch (...) {
        // Any other exception is internal; the pending part is unchanged.
        describe(error, "", "the Simulator failed internally");
        return failure(StatusCode::internal, "the Simulator failed internally");
      }
    }

    Status set_output_storage(const OutputStorage& value) noexcept {
      Status status = usable();
      if (!is_ok(status)) return status;
      if (!value.data) {
        if (value.bytes) {
          describe(error, "storage.bytes", "a nonzero size needs storage");
          return invalid("invalid output storage");
        }
        storage = {};
        return success();
      }
      if (reinterpret_cast<std::uintptr_t>(value.data) % 8 != 0) {
        describe(error, "storage.data", "must be 8-byte aligned (complex float32 pairs)");
        return invalid("invalid output storage");
      }
      const DeviceGuard device;
      status = device.check(error);
      if (!is_ok(status)) return status;
      const cudaError_t pending = cudaPeekAtLastError();
      cudaPointerAttributes attributes{};
      const cudaError_t result = cudaPointerGetAttributes(&attributes, value.data);
      if (result != cudaSuccess) {
        clear_own_error(pending);
        describe(error, "storage.data", "the pointer cannot be classified");
        return invalid("invalid output storage");
      }
      bool accepted = false;
      switch (value.device) {
        case Device::cuda:
          accepted = (attributes.type == cudaMemoryTypeDevice ||
                      attributes.type == cudaMemoryTypeManaged) &&
                     attributes.device == 0;
          break;
        case Device::cuda_managed:
          accepted = attributes.type == cudaMemoryTypeManaged;
          break;
        case Device::host_pinned:
          accepted = attributes.type == cudaMemoryTypeHost;
          break;
        case Device::host:
          accepted = attributes.type == cudaMemoryTypeHost ||
                     attributes.type == cudaMemoryTypeUnregistered;
          break;
      }
      if (!accepted) {
        describe(error, "storage.device", "the storage is not memory of the named kind");
        return invalid("invalid output storage");
      }
      storage = value;
      return success();
    }

    Status host_output(DwellOutput& out) noexcept {
      Status status = usable();
      if (!is_ok(status)) return status;
      if (!output_valid) {
        describe(error, "", "no dwell has run");
        return invalid("no dwell output");
      }
      if (host_readable(output.device)) {
        out = output;
        return success();
      }
      const DeviceGuard device;
      status = device.check(error);
      if (!is_ok(status)) return status;
      if (!host_copied) {
        if (host_capacity < output.bytes) {
          void* buffer = nullptr;
          // As the device buffer: the reservation is best-effort, the dwell's own size is not.
          std::size_t size = std::max(output.bytes, host_reserve);
          const cudaError_t pending = cudaPeekAtLastError();
          cudaError_t result = cudaMallocHost(&buffer, size);
          if (result != cudaSuccess && size > output.bytes) {
            clear_own_error(pending);
            size = output.bytes;
            result = cudaMallocHost(&buffer, size);
          }
          if (result != cudaSuccess) {
            clear_own_error(pending);
            describe(error, "", cudaGetErrorString(result));
            return failure(StatusCode::out_of_memory, "the pinned host copy cannot be allocated");
          }
          if (host_buffer) (void)cudaFreeHost(host_buffer);
          host_buffer = buffer;
          host_capacity = size;
        }
        const cudaError_t result = cudaMemcpyAsync(host_buffer,
                                                   output.data,
                                                   output.bytes,
                                                   cudaMemcpyDefault,
                                                   stream.handle());
        if (result != cudaSuccess) {
          describe(error, "", cudaGetErrorString(result));
          return fail(cuda_status(result));
        }
        status = stream.synchronize();
        if (!is_ok(status)) {
          describe(error, "", "the host copy failed");
          return fail(status);
        }
        host_copied = true;
      }
      out = output;
      out.data = host_buffer;
      out.device = Device::host_pinned;
      return success();
    }
  };

#if defined(CURF_SIMULATOR_TEST_HOOKS)
  namespace simulator_detail {
    namespace {
      // A Simulator is standard-layout with impl_ as its only member, so the object and its
      // first member are pointer-interconvertible: the test build reads impl_ without any
      // access declaration in the public header.
      static_assert(std::is_standard_layout_v<Simulator> &&
                    sizeof(Simulator) == sizeof(SimulatorImpl*));
      SimulatorImpl* impl_of(const Simulator& simulator) noexcept {
        return *reinterpret_cast<SimulatorImpl* const*>(&simulator);
      }
    }  // namespace

    bool set_probe(Simulator& simulator, const Probe& probe) noexcept {
      SimulatorImpl* impl = impl_of(simulator);
      if (!impl) return false;
      const Reservation reservation(impl->busy);
      if (!reservation.held()) return false;
      impl->probe = probe;
      return true;
    }

    bool dwell_record(const Simulator& simulator, DwellRecord& record) noexcept {
      SimulatorImpl* impl = impl_of(simulator);
      if (!impl) return false;
      const Reservation reservation(impl->busy);
      if (!reservation.held()) return false;
      try {
        record = impl->record;
        return true;
      } catch (const std::bad_alloc&) {
        return false;
      }
    }

    bool table_storage(const Simulator& simulator, TableStorage& storage) noexcept {
      SimulatorImpl* impl = impl_of(simulator);
      if (!impl) return false;
      const Reservation reservation(impl->busy);
      if (!reservation.held()) return false;
      const auto fields = [](const AntennaData& antenna) {
        std::array<TableStorage::Field, 4> out;
        std::size_t i = 0;
        for (const PatternData* pattern : {&antenna.transmit, &antenna.receive}) {
          const bool table = pattern->value.type == sim::AntennaType::table;
          out[i++] = table ? pattern->field_h : nullptr;
          out[i++] = table ? pattern->field_v : nullptr;
        }
        return out;
      };
      storage = {};
      storage.applied = fields(impl->current.antenna);
      storage.has_pending = impl->pending_antenna.has_value();
      if (impl->pending_antenna) storage.pending = fields(*impl->pending_antenna);
      return true;
    }
  }  // namespace simulator_detail
#endif

  Simulator::Simulator() noexcept : impl_(new(std::nothrow) Impl) {}

  Simulator::~Simulator() {
    if (!impl_) return;
    const DeviceGuard device;
    delete impl_;
  }

  Simulator::Simulator(Simulator&& other) noexcept : impl_(other.impl_) {
    other.impl_ = new (std::nothrow) Impl;
  }

  Simulator& Simulator::operator=(Simulator&& other) noexcept {
    if (this == &other) return *this;
    Impl* replacement = new (std::nothrow) Impl;
    if (impl_) {
      const DeviceGuard device;
      delete impl_;
    }
    impl_ = other.impl_;
    other.impl_ = replacement;
    return *this;
  }

  // Every member starts here: an allocation failure in the constructor, or an
  // overlapping call, refuses before touching any state.
#define CURF_SIMULATOR_ENTER()                                                             \
  if (!impl_) return failure(StatusCode::out_of_memory, "the Simulator is out of memory"); \
  const Reservation reservation(impl_->busy);                                              \
  if (!reservation.held()) return kBusy

  Status Simulator::setup(const SimulatorConfig& config) noexcept {
    CURF_SIMULATOR_ENTER();
    return impl_->setup(config);
  }

  Status Simulator::update_timing(const Timing& timing) noexcept {
    CURF_SIMULATOR_ENTER();
    return impl_->pend(impl_->pending_timing, [&](TimingData& data) {
      return own_timing(timing, impl_->current.mode, impl_->current.domain, data, impl_->error);
    });
  }

  Status Simulator::update_waveform(const Waveform& waveform) noexcept {
    CURF_SIMULATOR_ENTER();
    return impl_->pend(impl_->pending_waveform, [&](WaveformData& data) {
      return own_waveform(waveform, impl_->current.mode, impl_->current.domain, data, impl_->error);
    });
  }

  Status Simulator::update_receiver(const Receiver& receiver) noexcept {
    CURF_SIMULATOR_ENTER();
    return impl_->pend(impl_->pending_receiver, [&](ReceiverData& data) {
      return own_receiver(receiver, data, impl_->error);
    });
  }

  Status Simulator::update_antenna(const Antenna& antenna) noexcept {
    CURF_SIMULATOR_ENTER();
    // A table grid equal to the applied or the pending one shares its storage.
    const std::array<const AntennaData*, 2> shared{
        &impl_->current.antenna,
        impl_->pending_antenna ? &*impl_->pending_antenna : nullptr};
    return impl_->pend(impl_->pending_antenna, [&](AntennaData& data) {
      return own_antenna(antenna, data, impl_->error, shared);
    });
  }

  Status Simulator::update_beam(const Beam& beam) noexcept {
    CURF_SIMULATOR_ENTER();
    // Both sides take the same angles, replacing a pending update of either side.
    const Status status = impl_->pend(impl_->pending_transmit_beam, [&](Beam& data) {
      return own_beam(beam, data, impl_->error);
    });
    if (is_ok(status)) {
      impl_->pending_receive_beam = impl_->pending_transmit_beam;
      impl_->transmit_beam_both = impl_->receive_beam_both = true;
    }
    return status;
  }

  Status Simulator::update_beam(AntennaSide side, const Beam& beam) noexcept {
    CURF_SIMULATOR_ENTER();
    switch (side) {
      case AntennaSide::transmit: {
        const Status status = impl_->pend(impl_->pending_transmit_beam, [&](Beam& data) {
          return own_beam(beam, "beam.transmit.", data, impl_->error);
        });
        if (is_ok(status)) impl_->transmit_beam_both = false;
        return status;
      }
      case AntennaSide::receive: {
        const Status status = impl_->pend(impl_->pending_receive_beam, [&](Beam& data) {
          return own_beam(beam, "beam.receive.", data, impl_->error);
        });
        if (is_ok(status)) impl_->receive_beam_both = false;
        return status;
      }
    }
    Status status = impl_->usable();
    if (!is_ok(status)) return status;
    describe(impl_->error, "side", "is not an antenna side");
    return invalid("a Simulator input is outside its range");
  }

  Status Simulator::update_targets(const TargetUpdate& update) noexcept {
    CURF_SIMULATOR_ENTER();
    return impl_->pend(impl_->pending_targets, [&](TargetsData& data) {
      return own_targets(update, impl_->current.motions.size(), data, impl_->error);
    });
  }

  Status Simulator::update_platform(const PlatformTrajectory& trajectory) noexcept {
    CURF_SIMULATOR_ENTER();
    return impl_->pend(impl_->pending_platform, [&](TrajectoryData& data) {
      if (impl_->current.receiver_platform) {
        describe(impl_->error,
                 "platform",
                 "two platforms: name one with update_platform(entity_id, trajectory)");
        return invalid("a Simulator input is outside its range");
      }
      return own_trajectory(trajectory, "platform.", data, impl_->error);
    });
  }

  Status Simulator::update_platform(std::int64_t entity_id,
                                    const PlatformTrajectory& trajectory) noexcept {
    CURF_SIMULATOR_ENTER();
    Status status = impl_->usable();
    if (!is_ok(status)) return status;
    const ConfigData& current = impl_->current;
    if (!current.receiver_platform && entity_id == current.platform.entity_id)
      return impl_->pend(impl_->pending_platform, [&](TrajectoryData& data) {
        return own_trajectory(trajectory, "platform.", data, impl_->error);
      });
    if (current.receiver_platform && entity_id == current.platform.entity_id)
      return impl_->pend(impl_->pending_platform, [&](TrajectoryData& data) {
        return own_trajectory(trajectory,
                              trajectory_path(current.platform.index),
                              data,
                              impl_->error);
      });
    if (current.receiver_platform && entity_id == current.receiver_platform->entity_id)
      return impl_->pend(impl_->pending_receiver_platform, [&](TrajectoryData& data) {
        return own_trajectory(trajectory,
                              trajectory_path(current.receiver_platform->index),
                              data,
                              impl_->error);
      });
    describe(impl_->error, "entity_id", "names no platform of the configuration");
    return invalid("a Simulator input is outside its range");
  }

  Status Simulator::next_dwell(Epoch& start, double& duration_s) const noexcept {
    CURF_SIMULATOR_ENTER();
    Status status = impl_->usable();
    if (!is_ok(status)) return status;
    NextDwell next;
    status = impl_->next_dwell(next);
    if (!is_ok(status)) return status;
    start = next.start;
    duration_s = next.duration_s;
    return success();
  }

  Status Simulator::next_dwell(NextDwell& next) const noexcept {
    CURF_SIMULATOR_ENTER();
    Status status = impl_->usable();
    if (!is_ok(status)) return status;
    return impl_->next_dwell(next);
  }

  Status Simulator::set_output_storage(const OutputStorage& storage) noexcept {
    CURF_SIMULATOR_ENTER();
    return impl_->set_output_storage(storage);
  }

  Status Simulator::execute() noexcept {
    CURF_SIMULATOR_ENTER();
    return impl_->execute(std::nullopt);
  }

  Status Simulator::execute(Epoch start) noexcept {
    CURF_SIMULATOR_ENTER();
    return impl_->execute(start);
  }

  Status Simulator::device_output(DwellOutput& output) noexcept {
    CURF_SIMULATOR_ENTER();
    Status status = impl_->usable();
    if (!is_ok(status)) return status;
    if (!impl_->output_valid || host_only(impl_->output.device)) {
      describe(impl_->error,
               "",
               impl_->output_valid ? "the dwell is in caller host storage" : "no dwell has run");
      return invalid("no device output");
    }
    output = impl_->output;
    return success();
  }

  Status Simulator::host_output(DwellOutput& output) noexcept {
    CURF_SIMULATOR_ENTER();
    return impl_->host_output(output);
  }

  Status Simulator::dwell_start(Epoch& start) const noexcept {
    CURF_SIMULATOR_ENTER();
    Status status = impl_->usable();
    if (!is_ok(status)) return status;
    if (!impl_->output_valid) {
      describe(impl_->error, "", "no dwell has run");
      return invalid("no dwell has run");
    }
    start = impl_->last_start;
    return success();
  }

  Status Simulator::pulse_times(std::span<double> times_s, std::size_t& count) const noexcept {
    CURF_SIMULATOR_ENTER();
    Status status = impl_->usable();
    if (!is_ok(status)) return status;
    if (!impl_->output_valid) {
      describe(impl_->error, "", "no dwell has run");
      return invalid("no dwell has run");
    }
    count = impl_->pulse_times.size();
    if (times_s.size() < count) {
      describe(impl_->error, "times_s", "the span is shorter than the dwell's pulses");
      return invalid("the span is too short");
    }
    std::copy(impl_->pulse_times.begin(), impl_->pulse_times.end(), times_s.begin());
    return success();
  }

  Status Simulator::pulse_info(std::span<PulseInfo> info, std::size_t& count) const noexcept {
    CURF_SIMULATOR_ENTER();
    Status status = impl_->usable();
    if (!is_ok(status)) return status;
    if (!impl_->output_valid) {
      describe(impl_->error, "", "no dwell has run");
      return invalid("no dwell has run");
    }
    count = impl_->pulse_infos.size();
    if (info.size() < count) {
      describe(impl_->error, "info", "the span is shorter than the dwell's pulses");
      return invalid("the span is too short");
    }
    std::copy(impl_->pulse_infos.begin(), impl_->pulse_infos.end(), info.begin());
    return success();
  }

  Status Simulator::ddm_description(sim::DdmDescription& out) const noexcept {
    CURF_SIMULATOR_ENTER();
    const Status status = impl_->usable();
    if (!is_ok(status)) return status;
    const ConfigData& config = impl_->current;
    if (!impl_->output_valid || config.mode != Mode::fmcw || !config.ramp.ddm()) {
      describe(impl_->error, "", "no completed FMCW DDM dwell");
      return invalid("no completed FMCW DDM dwell");
    }
    static constexpr simulator_detail::Vec3 origin{};
    sim::DdmDescription value{};
    value.triangle = config.ramp.value.sweep == sim::Sweep::triangle;
    value.ramps = config.timing.value.pulses;
    value.num_tx = static_cast<std::int32_t>(
        std::max<std::size_t>(1, config.antenna.tx_offsets_body_m.size()));
    value.doppler_offsets = config.ramp.ddm_doppler_offsets;
    value.initial_phase_rad = config.ramp.ddm_initial_phase_rad;
    if (config.ramp.ddm_phase_codes_rad) value.phase_codes_rad = *config.ramp.ddm_phase_codes_rad;
    value.tx_offsets_body_m = config.antenna.tx_offsets_body_m;
    if (config.antenna.tx_offset_body_m)
      value.tx_offsets_body_m = {&*config.antenna.tx_offset_body_m, 1};
    if (value.tx_offsets_body_m.empty()) value.tx_offsets_body_m = {&origin, 1};
    value.rx_offsets_body_m = config.antenna.rx_offsets_body_m;
    if (value.rx_offsets_body_m.empty()) value.rx_offsets_body_m = {&origin, 1};
    out = value;
    return success();
  }

  Status Simulator::noise_power(double& power_w) const noexcept {
    CURF_SIMULATOR_ENTER();
    Status status = impl_->usable();
    if (!is_ok(status)) return status;
    if (!impl_->output_valid) {
      describe(impl_->error, "", "no dwell has run");
      return invalid("no dwell has run");
    }
    power_w = impl_->noise_power;
    return success();
  }

  Status Simulator::collection(SarDescription& description) const noexcept {
    CURF_SIMULATOR_ENTER();
    Status status = impl_->usable();
    if (!is_ok(status)) return status;
    if (!impl_->output_valid) {
      describe(impl_->error, "", "no dwell has run");
      return invalid("no dwell has run");
    }
    const ConfigData& current = impl_->current;
    if (current.mode != Mode::sar) {
      describe(impl_->error, "mode", "the collection description applies to Mode::sar only");
      return invalid("the mode is not sar");
    }
    SarDescription result;
    result.start = impl_->last_start;
    result.pulses = current.timing.value.pulses;
    result.samples = current.timing.value.samples;
    result.sample_rate_hz = current.timing.value.sample_rate_hz;
    result.sample_delay_s = current.timing.value.sample_delay_s;
    result.waveform = current.waveform.value;
    result.waveform.chips = current.waveform.chips;
    result.transmit_time_s = impl_->pulse_times;
    result.transmit_position_m = impl_->transmit_positions;
    result.receive_position_m = impl_->receive_positions;
    result.domain = current.domain;
    if (frequency_domain(current)) {
      // The axis as the blocks declared it, and what the dwell declared to the timeline.
      result.first_frequency_hz = impl_->axis0;
      result.frequency_step_hz = impl_->axis_step;
      result.scene_reference_m = current.sar.scene_reference_m;
      result.delay_support_s = fd_delay_support(current);
    }
    description = result;
    return success();
  }

  Status Simulator::last_dwell(sim::DwellReport& report) const noexcept {
    CURF_SIMULATOR_ENTER();
    Status status = impl_->usable();
    if (!is_ok(status)) return status;
    if (!impl_->has_dwell) {
      describe(impl_->error, "", "no dwell has run");
      return invalid("no dwell has run");
    }
    sim::DwellRoute route = sim::DwellRoute::as_prepared;
    switch (impl_->last_route) {
      case Route::prepared:
        route = sim::DwellRoute::as_prepared;
        break;
      case Route::in_place:
        route = sim::DwellRoute::in_place;
        break;
      case Route::rebuilt:
        route = sim::DwellRoute::rebuilt;
        break;
    }
    report = {route, impl_->last_reason};
    return success();
  }

  const config::Error& Simulator::last_error() const noexcept {
    static const config::Error kNone{};
    return impl_ ? impl_->error : kNone;
  }

#undef CURF_SIMULATOR_ENTER
}  // namespace curf
