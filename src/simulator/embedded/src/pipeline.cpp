// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The pipeline of one dwell from the typed configuration, through the scenario parser
 * and builders.
 *
 * The typed values become a scenario-shaped tree (the scenario file's keys, plain SI values),
 * which parse_scenario reads with every default and derivation the scenario path applies; the
 * scenario builders then write the simulation models and stages. The typed path edits the
 * result only where the scenario cannot express it: the scene's trajectory targets (the
 * point scene's trajectory mode, which a re-arm can replace in place), sampled platforms,
 * the timeline's staggered PRI, jitter, transmit loss, transmission-ID offset and receive
 * reference for analytic patterns (fast time; FMCW: transmit loss only), the waveform's chip
 * reservation (capacity.max_chips), and the execution section of a Session (memory plan, queue
 * budget, work limits sized from the capacity). With TargetsIn::arrays the scene's trajectory
 * targets are left out of the tree (the Simulator loads them after prepare with a restage),
 * so the tree depends on the targets only through their forward-scatter list.
 *
 * The build is arranged by what varies:
 * - the mode (a switch on ConfigData::mode): the radar section's timing and transmit keys
 *   between the keys every mode shares (radar_section), the mode's own scenario sections
 *   (mode_sections), the timeline edits (edit_timeline), the block shape that sizes the work
 *   limits (block_shape), whether blocks hear earlier pulses (history_pulses), the
 *   planned block size (planned_windows) and the typed paths of its radar keys (mode_paths).
 *   SAR in the time domain is the pulse-Doppler radar without history pulses: it shares the
 *   pulse keys, timeline edits and block shape, and adds the image section its scenario
 *   requires. SAR in the frequency domain writes the frequency step in place of the sample rate
 *   and delay, the scene reference point and delay support as the image section's center and
 *   support, and a later dwell's transmission IDs as the scenario's list (the stepped-frequency
 *   timeline has no ID offset; the scenario moves the timeline's and the phase error's IDs
 *   together); its timeline edit writes the per-pulse SRP Doppler the Simulator computes
 *   (sar_fd.cpp) when the scenario cannot (a platform on knots, explicit times, a linear
 *   model pinned to another reference). FMCW writes `radar.ramp` in place of the waveform,
 * transmission IDs and history pulses, and carries a later dwell's IDs in its first window
 * (DwellShape::first_window), which the scenario's rules turn into the timeline's first ramp ID,
 * every block's first window and the phase-error IDs; its dechirped timeline has no timing block
 * and no ID offset to edit;
 * - the geometry: the scenario's `platform` (monostatic), or its `platforms` with the radar's
 *   transmitter and receiver roles (bistatic), and the sampled trajectory of each platform
 *   with knots (geometry_sections, edit_platform);
 * - the scene content (kContents): each kind writes its scenario section, edits what the
 *   builders made of it for the dwell's identity (land clutter and terrain pin their motion
 *   clocks to the first dwell's start, the sea its time origin through its section), states the
 *   work its mechanism can produce per block, lists the typed paths of its scenario keys and of
 *   its models' params, says whether the bistatic geometry supports it and whether its models
 *   can run a second dwell. Point targets, land clutter, terrain, the sea, the meshes and the
 *   vessel wakes are the kinds; a terrain or sea scene without targets binds no point mechanism
 *   (points_bound).
 */
#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <curf/simulator/runtime/planning.hpp>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "internal.hpp"
#include "radio/ddm_code.hpp"
#include "spec.hpp"

namespace curf::simulator_detail {
  namespace {
    using scenario_detail::Node;

    constexpr std::int64_t kInt64Max = std::numeric_limits<std::int64_t>::max();
    // Default work limits of the scenario path; the typed path only raises them.
    constexpr std::int64_t kDefaultMaxCarriers = 4096, kDefaultMaxPaths = 100000000,
                           kDefaultMaxBytes = 33554432;
    // Host queue budget of the Session (execution.host_memory_budget).
    constexpr std::int64_t kHostQueueBytes = 1073741824;

    ParamTree object(std::initializer_list<std::pair<std::string_view, ParamTree>> entries) {
      ParamTree result = ParamTree::object();
      for (const auto& [key, value] : entries) result.set(key, value);
      return result;
    }
    ParamTree vec3(const Vec3& value) { return ParamTree::list({value[0], value[1], value[2]}); }
    ParamTree pair(const Complex& value) { return ParamTree::list({value[0], value[1]}); }
    ParamTree quat(const Quat& value) {
      return ParamTree::list({value[0], value[1], value[2], value[3]});
    }
    template <class T, class Convert>
    ParamTree rows(const std::vector<T>& values, Convert convert) {
      ParamTree list = ParamTree::list();
      for (const T& value : values) list.push(convert(value));
      return list;
    }
    ParamTree reals(const std::vector<double>& values) {
      return rows(values, [](double value) { return ParamTree(value); });
    }
    ParamTree jones_tree(const std::array<Complex, 2>& value) {
      return ParamTree::list({pair(value[0]), pair(value[1])});
    }

    // A 64-bit RNG word as 0x hex text, the form the scenario defaults use.
    ParamTree rng_word(std::uint64_t word) {
      char text[19];
      std::snprintf(text, sizeof(text), "0x%016" PRIx64, word);
      return {std::string(text)};
    }

    // Hamilton product a * b of [w, x, y, z] quaternions.
    Quat multiply(const Quat& a, const Quat& b) {
      return {a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
              a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
              a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
              a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]};
    }

    const char* family_name(PatternFamily family) {
      switch (family) {
        case PatternFamily::gaussian:
          return "gaussian";
        case PatternFamily::sinc:
          return "sinc";
        case PatternFamily::cos_n:
          return "cos_n";
        case PatternFamily::isotropic:
          return "isotropic";
      }
      return "";
    }

    void family_fields(ParamTree& block, const AntennaPattern& p) {
      block.set("family", family_name(p.family));
      switch (p.family) {
        case PatternFamily::gaussian:
          block.set("az_beamwidth_rad", p.az_beamwidth_rad);
          block.set("el_beamwidth_rad", p.el_beamwidth_rad);
          break;
        case PatternFamily::sinc:
          block.set("az_null_rad", p.az_null_rad);
          block.set("el_null_rad", p.el_null_rad);
          break;
        case PatternFamily::cos_n:
          block.set("az_exponent", p.az_exponent);
          block.set("el_exponent", p.el_exponent);
          break;
        case PatternFamily::isotropic:
          break;
      }
    }

    // `radar.tx_antenna` or `radar.rx_antenna`.
    ParamTree antenna_block(const PatternData& data, const Beam& beam) {
      const AntennaPattern& p = data.value;
      ParamTree block = ParamTree::object();
      switch (p.type) {
        case AntennaType::isotropic:
          block.set("type", "isotropic");
          block.set("power_gain", p.power_gain);
          return block;
        case AntennaType::analytic:
          block.set("type", "analytic");
          family_fields(block, p);
          break;
        case AntennaType::polarized: {
          block.set("type", "polarized");
          family_fields(block, p);
          static constexpr const char* kKinds[] = {"H", "V", "RHC", "LHC", "slant", "explicit"};
          const Polarization& polarization = p.polarization;
          ParamTree value = object({{"kind", kKinds[static_cast<int>(polarization.kind)]}});
          if (polarization.kind == PolarizationKind::slant)
            value.set("angle_rad", polarization.angle_rad);
          if (polarization.kind == PolarizationKind::explicit_jones)
            value.set("jones", jones_tree(polarization.jones));
          block.set("polarization", value);
          break;
        }
        case AntennaType::table: {
          block.set("type", "table");
          block.set("coordinate_system", "az_el");
          block.set("field_unit", "sqrt_gain");
          block.set("reference_frequency_hz", p.table.reference_frequency_hz);
          // The grid itself goes to the model as arrays once the pipeline is configured
          // (Session::load_antenna_table), not through the tree.
          block.set("azimuth_count", static_cast<std::int64_t>(data.azimuth_rad.size()));
          block.set("elevation_count", static_cast<std::int64_t>(data.elevation_rad.size()));
          block.set("outside",
                    object({{"kind", "constant"},
                            {"h", pair(p.table.outside_h)},
                            {"v", pair(p.table.outside_v)}}));
          block.set("phase_center_body_m", ParamTree::list({0.0, 0.0, 0.0}));
          break;
        }
      }
      block.set("power_gain", p.power_gain);
      block.set("pattern_to_body", quat(steered(p.pattern_to_body, beam)));
      return block;
    }

    ParamTree waveform_block(const WaveformData& data) {
      const Waveform& w = data.value;
      ParamTree block = ParamTree::object();
      const auto chip_timing = [&] {
        block.set("chip_duration", w.chip_duration_s);
        block.set("support_origin", w.support_origin_s);
      };
      const auto setup_bytes = [&] {
        if (w.maximum_setup_bytes != kInt64Max)
          block.set("maximum_setup_bytes", w.maximum_setup_bytes);
      };
      switch (w.family) {
        case WaveformFamily::lfm:
          block.set("family", "lfm");
          block.set("duration", w.duration_s);
          block.set("bandwidth", w.bandwidth_hz);
          break;
        case WaveformFamily::gaussian:
          block.set("family", "gaussian");
          block.set("sigma", w.sigma_s);
          block.set("support_sigma", w.support_sigma);
          break;
        case WaveformFamily::rectangular:
          block.set("family", "rectangular");
          block.set("duration", w.duration_s);
          block.set("support_origin", w.support_origin_s);
          break;
        case WaveformFamily::barker13:
          block.set("family", "barker13");
          chip_timing();
          break;
        case WaveformFamily::phase_code:
          block.set("family", "phase_code");
          chip_timing();
          block.set("chips", rows(data.chips, pair));
          break;
        case WaveformFamily::barker:
          block.set("family", "barker");
          block.set("chip_count", w.chip_count);
          chip_timing();
          setup_bytes();
          break;
        case WaveformFamily::polyphase: {
          static constexpr const char* kCodes[] = {"frank", "p1", "p2", "p3", "p4", "zadoff_chu"};
          block.set("family", "polyphase");
          block.set("code", kCodes[static_cast<int>(w.code)]);
          block.set("chip_count", w.chip_count);
          chip_timing();
          block.set("sequence_index", w.sequence_index);
          setup_bytes();
          break;
        }
        case WaveformFamily::stepped_fm:
          block.set("family", "stepped_fm");
          block.set("sample_rate_hz", w.sample_rate_hz);
          block.set("num_steps", w.num_steps);
          block.set("step_duration_s", w.step_duration_s);
          block.set("frequency_step_hz", w.frequency_step_hz);
          block.set("start_frequency_hz", w.start_frequency_hz);
          block.set("frequency_offset_hz", w.frequency_offset_hz);
          setup_bytes();
          break;
        case WaveformFamily::fmcw:
          break;
        case WaveformFamily::ideal_fd:
          block.set("family", "ideal_fd");
          block.set("pulse_energy", w.pulse_energy_s);
          break;
      }
      return block;
    }

    ParamTree receiver_block(const ReceiverData& data) {
      const Receiver& r = data.value;
      ParamTree block = ParamTree::object();
      if (r.gate_s) block.set("gate_s", pair(*r.gate_s));
      if (r.stc)
        block.set("stc",
                  object({{"range_m", r.stc->range_m},
                          {"exponent", r.stc->exponent},
                          {"max_attenuation_db", r.stc->max_attenuation_db}}));
      if (r.noise) {
        const Noise& n = *r.noise;
        block.set("system_loss", n.system_loss);
        if (n.mode == NoiseMode::hardware) {
          ParamTree noise =
              object({{"temperature_k", n.temperature_k}, {"noise_factor", n.noise_factor}});
          if (n.bandwidth_hz) noise.set("bandwidth_hz", *n.bandwidth_hz);
          block.set("noise", noise);
        } else if (n.mode == NoiseMode::rms)
          block.set("noise", object({{"rms_sqrt_w", n.rms_sqrt_w}}));
      }
      if (r.phase_error) {
        if (r.phase_error->mode == PhaseErrorMode::table)
          block.set("phase_error",
                    object({{"phase_rad", reals(data.phase_rad)}, {"source_id", data.source_id}}));
        else
          block.set("phase_error",
                    object({{"quadratic_rad", r.phase_error->quadratic_rad},
                            {"cubic_rad", r.phase_error->cubic_rad}}));
      }
      if (r.filter) {
        static constexpr const char* kFamilies[] = {"butterworth", "chebyshev1", "bessel"};
        ParamTree filter = object({{"family", kFamilies[static_cast<int>(r.filter->family)]},
                                   {"order", r.filter->order}});
        if (r.filter->cutoff_hz) filter.set("cutoff_hz", *r.filter->cutoff_hz);
        if (r.filter->ripple_db) filter.set("ripple_db", *r.filter->ripple_db);
        filter.set("compensate_delay", r.filter->compensate_delay);
        block.set("filter", filter);
      }
      if (r.gain) block.set("gain", *r.gain);
      if (r.iq)
        block.set("iq",
                  object({{"gain_i", r.iq->gain_i},
                          {"gain_q", r.iq->gain_q},
                          {"quadrature_error_rad", r.iq->quadrature_error_rad}}));
      if (r.dc_sqrt_w) block.set("dc_sqrt_w", pair(*r.dc_sqrt_w));
      if (r.adc) {
        ParamTree adc = object({{"bits", r.adc->bits}});
        if (r.adc->noise_lsb) adc.set("noise_lsb", *r.adc->noise_lsb);
        if (r.adc->headroom_db) adc.set("headroom_db", *r.adc->headroom_db);
        if (r.adc->full_scale_sqrt_w) adc.set("full_scale_sqrt_w", *r.adc->full_scale_sqrt_w);
        block.set("adc", adc);
      }
      if (r.correction)
        block.set(
            "correction",
            object({{"coefficient", pair(r.correction->coefficient)}, {"id", data.correction_id}}));
      if (!data.blanks_s.empty()) block.set("blanks_s", rows(data.blanks_s, pair));
      return block;
    }

    constexpr const char* kFluctuations[] = {"swerling_0",
                                             "swerling_1",
                                             "swerling_2",
                                             "swerling_3",
                                             "swerling_4"};

    // A map without `keys`, in order.
    Node without(const Node& map, std::initializer_list<std::string_view> keys) {
      Node result = Node::map();
      for (const auto& [key, value] : map.entries())
        if (std::find(keys.begin(), keys.end(), key) == keys.end()) result.set(key, value);
      return result;
    }

    Node node_reals(const std::vector<double>& values) {
      Node list = Node::list();
      for (const double value : values) list.push(value);
      return list;
    }
    Node node_vec3_rows(const std::vector<Vec3>& values) {
      Node list = Node::list();
      for (const Vec3& value : values) list.push(Node::list({value[0], value[1], value[2]}));
      return list;
    }

    // Node -> ParamTree; counts the values (convert).
    ParamTree to_tree(const Node& node, std::size_t& count) {
      ++count;
      switch (node.kind()) {
        case Node::Kind::null:
          return {};
        case Node::Kind::boolean:
          return {node.boolean()};
        case Node::Kind::integer:
          return {node.integer()};
        case Node::Kind::real:
          return {node.real()};
        case Node::Kind::string:
          return {node.string()};
        case Node::Kind::list: {
          ParamTree list = ParamTree::list();
          for (const Node& item : node.items()) list.push(to_tree(item, count));
          return list;
        }
        case Node::Kind::map: {
          ParamTree map = ParamTree::object();
          for (const auto& [key, value] : node.entries()) map.set(key, to_tree(value, count));
          return map;
        }
      }
      return {};
    }

    std::int64_t product(std::int64_t a, std::int64_t b) {
      if (a <= 0 || b <= 0) return 0;
      return a > kInt64Max / b ? kInt64Max : a * b;
    }
    std::int64_t sum(std::int64_t a, std::int64_t b) {
      return a > kInt64Max - b ? kInt64Max : a + b;
    }

    // A scenario key prefix and the typed part that sets it.
    using PathMapping = std::pair<std::string_view, std::string_view>;

    // The most one block of a dwell holds, for sizing the work limits: receive windows,
    // transmit rows per window, receive channels and samples per window; `legs` is their
    // window x row x channel product.
    struct BlockShape {
      std::int64_t windows = 0, tx_rows = 0, channels = 0, samples = 0, legs = 0;
    };

    // What one source of carriers can produce in one block: carriers (and as many paths) and
    // bytes of carrier data.
    struct WorkNeed {
      std::int64_t carriers = 0, bytes = 0;
    };
    void add(WorkNeed& total, const WorkNeed& need) {
      total.carriers = sum(total.carriers, need.carriers);
      total.bytes = sum(total.bytes, need.bytes);
    }

    // ---------------------------------------------------------------------------------------
    // The radar, by mode. Every mode writes the radar section's head and tail; between them
    // the mode writes its timing and transmit keys, and after the builders it edits its
    // timeline for what the scenario cannot author.

    // Keys every mode writes first: identity (the first window of the dwell's shape: FMCW
    // moves it by the ID offset), carrier and power.
    void radar_head(const ConfigData& config, const DwellIdentity& identity, ParamTree& radar) {
      radar.set("id", config.advanced.radar_id);
      radar.set("collection_id", identity.collection_id);
      radar.set("first_window", dwell_shape(config, identity).first_window);
      radar.set("carrier_hz", config.waveform.value.carrier_hz);
      radar.set("peak_power_w", config.waveform.value.peak_power_w);
    }

    // Pulse-Doppler and SAR: fixed-PRF pulse timing, fast-time sampling (the frequency step in
    // the frequency domain), history pulses (pulse-Doppler only: the SAR scenario refuses the
    // key even at 0), the transmission IDs and the pulsed waveform. The frequency domain
    // writes dwell `identity`'s IDs, the base IDs plus its offset, since its timeline takes no
    // offset.
    void pulse_keys(const ConfigData& config, const DwellIdentity& identity, ParamTree& radar) {
      const Timing& timing = config.timing.value;
      radar.set("pulses", timing.pulses);
      // A staggered or explicit timeline replaces the PRF afterwards; the scenario needs one
      // (it reads it only for the generated timing, which the edit then drops).
      double prf_hz = timing.prf_hz;
      if (!config.timing.pri_pattern_s.empty()) prf_hz = 1 / config.timing.pri_pattern_s.front();
      if (const std::vector<double>& times = config.timing.pulse_times_s; !times.empty()) {
        prf_hz = times.size() >= 2 ? 1 / (times[1] - times[0]) : 1.0;
        if (!std::isfinite(prf_hz)) prf_hz = 1.0;
      }
      radar.set("prf_hz", prf_hz);
      radar.set("samples", timing.samples);
      const bool frequency = frequency_domain(config);
      if (frequency) {
        radar.set("frequency_step_hz", config.sar.frequency_step_hz);
      } else {
        radar.set("sample_rate_hz", timing.sample_rate_hz);
        radar.set("sample_delay_s", timing.sample_delay_s);
      }
      if (config.mode == Mode::pulse_doppler) radar.set("history_pulses", timing.history_pulses);
      // Without listed IDs (and no offset) the scenario's default applies: 1 to `pulses`.
      const std::int64_t offset = frequency ? identity.id_offset : 0;
      if (!config.timing.transmission_ids.empty() || offset != 0) {
        std::vector<std::int64_t> base;
        receive_ids(config, offset, base);
        ParamTree ids = ParamTree::list();
        for (const std::int64_t id : base) ids.push(id);
        radar.set("transmission_ids", std::move(ids));
      }
      radar.set("waveform", waveform_block(config.waveform));
    }

    // FMCW: the ramp timing and sampling, and `radar.ramp`, whose optional keys are written
    // only when set (an empty tx_sequence leaves the timeline's default [0]). The scenario
    // forbids waveform, transmission_ids and history_pulses.
    void ramp_keys(const ConfigData& config, ParamTree& radar) {
      const Timing& timing = config.timing.value;
      const Ramp& r = config.ramp.value;
      radar.set("pulses", timing.pulses);
      radar.set("prf_hz", timing.prf_hz);
      radar.set("samples", timing.samples);
      radar.set("sample_rate_hz", timing.sample_rate_hz);
      radar.set("sample_delay_s", timing.sample_delay_s);
      static constexpr const char* kSweeps[] = {"up", "down", "triangle"};
      ParamTree ramp = object({{"duration_s", r.duration_s},
                               {"slope_hz_per_s", r.slope_hz_per_s},
                               {"sweep", kSweeps[static_cast<int>(r.sweep)]}});
      if (r.author_sample_rate_hz != 0) ramp.set("author_sample_rate_hz", r.author_sample_rate_hz);
      ramp.set("origin_s", r.origin_s);
      ramp.set("history_ramps", r.history_ramps);
      if (!config.ramp.tx_sequence.empty()) {
        ParamTree sequence = ParamTree::list();
        for (const std::int64_t antenna : config.ramp.tx_sequence) sequence.push(antenna);
        ramp.set("tx_sequence", std::move(sequence));
      }
      if (config.ramp.ddm()) {
        ParamTree ddm =
            object({{"num_tx",
                     static_cast<std::int64_t>(
                         std::max<std::size_t>(1, config.antenna.tx_offsets_body_m.size()))}});
        if (!config.ramp.ddm_doppler_offsets.empty())
          ddm.set("doppler_offsets", reals(config.ramp.ddm_doppler_offsets));
        if (!config.ramp.ddm_initial_phase_rad.empty())
          ddm.set("initial_phase_rad", reals(config.ramp.ddm_initial_phase_rad));
        if (config.ramp.ddm_phase_codes_rad)
          ddm.set("phase_codes_rad", reals(*config.ramp.ddm_phase_codes_rad));
        ramp.set("ddm", std::move(ddm));
      }
      radar.set("ramp", std::move(ramp));
    }

    // Keys every mode writes last: antennas (each steered by its side's beam), polarization
    // reference, propagation, receive array, synthesis options and the receive chain.
    void radar_tail(const ConfigData& config, ParamTree& radar) {
      radar.set("tx_antenna", antenna_block(config.antenna.transmit, config.transmit_beam));
      radar.set("rx_antenna", antenna_block(config.antenna.receive, config.receive_beam));
      if (config.antenna.nominal_rx_jones)
        radar.set("nominal_rx_jones", jones_tree(*config.antenna.nominal_rx_jones));
      const Propagation& propagation = config.advanced.propagation;
      if (propagation.type == PropagationType::constant_loss)
        radar.set("propagation",
                  object({{"type", "constant_loss"},
                          {"one_way_power_loss", propagation.one_way_power_loss}}));
      else
        radar.set("propagation", object({{"type", "vacuum"}}));
      if (config.antenna.has_array) {
        ParamTree array =
            object({{"rx_offsets_body_m", rows(config.antenna.rx_offsets_body_m, vec3)}});
        if (!config.antenna.tx_offsets_body_m.empty())
          array.set("tx_offsets_body_m", rows(config.antenna.tx_offsets_body_m, vec3));
        else if (config.antenna.tx_offset_body_m)
          array.set("tx_offsets_body_m", ParamTree::list({vec3(*config.antenna.tx_offset_body_m)}));
        radar.set("array", std::move(array));
      }
      const Synthesis& synthesis = config.advanced.synthesis;
      ParamTree synthesize = ParamTree::object();
      if (synthesis.delay_sampling != DelaySampling::automatic)
        synthesize.set("delay_sampling",
                       synthesis.delay_sampling == DelaySampling::analytic_fractional
                           ? "analytic_fractional"
                           : "integer_sample_hold");
      synthesize.set(
          "motion",
          synthesis.motion == PulseMotion::stop_and_hop ? "stop_and_hop" : "intra_pulse_velocity");
      if (synthesis.direct_path) synthesize.set("direct_path", true);
      radar.set("synthesis", std::move(synthesize));
      ParamTree receiver = receiver_block(config.receiver);
      if (receiver.size()) radar.set("receiver", std::move(receiver));
    }

    // The scenario's `radar` section of one dwell.
    ParamTree radar_section(const ConfigData& config, const DwellIdentity& identity) {
      ParamTree radar = ParamTree::object();
      radar_head(config, identity, radar);
      switch (config.mode) {
        case Mode::pulse_doppler:
        case Mode::sar:
          pulse_keys(config, identity, radar);
          break;
        case Mode::fmcw:
          ramp_keys(config, radar);
          break;
      }
      radar_tail(config, radar);
      return radar;
    }

    // The scenario sections a mode requires besides the radar (none for pulse-Doppler and
    // FMCW). SAR: `processing.image`, whose grid only the image formation stages read (the
    // expansion's post-IQ part, which the build never adds), so a fixed placeholder grid
    // cannot change the IQ. In the frequency domain its center is the scene reference point
    // and its delay support the dwell's (fd_delay_support): the timeline declares both.
    void mode_sections(const ConfigData& config, ParamTree& root) {
      switch (config.mode) {
        case Mode::pulse_doppler:
          return;
        case Mode::sar: {
          const bool frequency = frequency_domain(config);
          ParamTree image = object(
              {{"center_m",
                frequency ? vec3(config.sar.scene_reference_m) : ParamTree::list({0.0, 0.0, 0.0})},
               {"nx", 1},
               {"ny", 1},
               {"dx_m", 1.0},
               {"dy_m", 1.0},
               {"method", "exact"}});
          if (frequency) {
            const std::array<double, 2> support = fd_delay_support(config);
            image.set("delay_support_s", ParamTree::list({support[0], support[1]}));
          }
          root.set("processing", object({{"image", image}}));
          return;
        }
        case Mode::fmcw:
          return;
      }
    }

    // Pulse-Doppler timeline features the scenario cannot author: staggered PRI, jitter,
    // explicit pulse times, transmit loss and the transmission-ID offset of a later dwell, in
    // the fast-time timing block. Explicit times replace the timing block with the timeline's
    // pulse_times_s and the IDs' list (the scenario writes contiguous IDs as the generated
    // rule timing.first_transmission_id, which explicit times cannot take).
    void edit_pulse_timeline(const ConfigData& config,
                             const DwellIdentity& identity,
                             scenario_detail::Pipeline& pipeline) {
      const Timing& timing = config.timing.value;
      const Node* timeline = pipeline.models.find(std::string(kTimelineModel));
      const Node* built = timeline ? timeline->find("params") : nullptr;
      const Node* built_timing = built ? built->find("timing") : nullptr;
      if (!built_timing) throw std::logic_error("the pulse timeline has no timing block");
      Node timeline_model = *timeline;
      Node params = *built;
      Node timing_node = *built_timing;
      if (!config.timing.pri_pattern_s.empty()) {
        timing_node = without(timing_node, {"prf_hz"});
        timing_node.set("mode", "staggered_pri");
        timing_node.set("pri_pattern_s", node_reals(config.timing.pri_pattern_s));
      }
      // The stepped-frequency timing has no jitter keys (frequency-domain jitter is refused).
      const bool frequency = frequency_domain(config);
      if (timing.jitter_bound_s != 0) timing_node.set("jitter_bound_s", timing.jitter_bound_s);
      if (timing.jitter_seed != 0 && !frequency) timing_node.set("jitter_seed", timing.jitter_seed);
      if (!config.timing.pulse_times_s.empty()) {
        params = without(params, {"timing"});
        params.set("pulse_times_s", node_reals(config.timing.pulse_times_s));
        if (const Node* first = timing_node.find("first_transmission_id")) {
          Node ids = Node::list();
          for (std::int64_t i = 0; i < timing.pulses; ++i) ids.push(first->integer() + i);
          params.set("transmission_ids", ids);
        }
      } else {
        params.set("timing", timing_node);
      }
      if (config.waveform.value.tx_loss != 1) params.set("tx_loss", config.waveform.value.tx_loss);
      // A later dwell continues the transmission IDs of the earlier ones (in the frequency
      // domain through the scenario's IDs, pulse_keys).
      if (identity.id_offset != 0 && !frequency)
        params.set("transmission_id_offset", identity.id_offset);
      // A beam steered in elevation tilts an analytic pattern, which then reports itself
      // polarized; the scatter stage needs an authored receive reference for that. The scenario
      // authors H only for a pattern that is already tilted, so a monostatic pipeline that can
      // take a beam in place (rearm_blocker) authors the same H for every analytic pattern, and
      // a steer applied in place needs nothing the composed pipeline lacks. H is also the
      // reference an untilted scalar pair is checked against, and the timeline's default, so
      // no sample changes. (The bistatic geometry refuses a tilted analytic pattern.)
      if (!frequency && !config.receiver_platform && rearm_blocker(config) == nullptr &&
          params.find("nominal_rx_jones") == nullptr &&
          (config.antenna.transmit.value.type == AntennaType::analytic ||
           config.antenna.receive.value.type == AntennaType::analytic))
        params.set("nominal_rx_jones",
                   Node::list({Node::list({1.0, 0.0}), Node::list({0.0, 0.0})}));
      timeline_model.set("params", params);
      pipeline.models.set(std::string(kTimelineModel), timeline_model);
    }

    // The phase-error effect looks each window up by its nominal transmission ID, which the
    // timeline offsets; the scenario lists the base IDs, so they move by the same offset (the
    // phases stay in pulse order).
    void edit_phase_error(const DwellIdentity& identity, scenario_detail::Pipeline& pipeline) {
      const Node* phase = pipeline.models.find(std::string(kPhaseErrorModel));
      if (!phase || identity.id_offset == 0) return;
      Node phase_model = *phase;
      Node phase_params = *phase_model.find("params");
      if (const Node* first = phase_params.find("first_transmission_id")) {
        phase_params.set("first_transmission_id", first->integer() + identity.id_offset);
      } else if (const Node* listed = phase_params.find("transmission_ids")) {
        Node moved = Node::list();
        for (const Node& id : listed->items()) moved.push(id.integer() + identity.id_offset);
        phase_params.set("transmission_ids", moved);
      }
      phase_model.set("params", phase_params);
      pipeline.models.set(std::string(kPhaseErrorModel), phase_model);
    }

    // SAR in the frequency domain: the SRP Doppler of each pulse, when the scenario's values
    // (from its platform keys at the generated pulse times) are not the platform's
    // (fd_doppler_written).
    void edit_doppler(const ConfigData& config,
                      const DwellIdentity& identity,
                      scenario_detail::Pipeline& pipeline) {
      if (!fd_doppler_written(config, identity)) return;
      const Node* timeline = pipeline.models.find(std::string(kTimelineModel));
      const Node* built = timeline ? timeline->find("params") : nullptr;
      if (built == nullptr || built->find("sar_afdop") == nullptr)
        throw std::logic_error("the stepped-frequency timeline has no sar_afdop");
      Node timeline_model = *timeline;
      Node params = *built;
      params.set("sar_afdop", node_reals(fd_doppler(config, identity)));
      timeline_model.set("params", params);
      pipeline.models.set(std::string(kTimelineModel), timeline_model);
    }

    // FMCW: the transmit loss, which the scenario cannot author. The dechirped timeline has no
    // timing block and no ID offset: the first window carries the identity.
    void edit_ramp_timeline(const ConfigData& config, scenario_detail::Pipeline& pipeline) {
      if (config.waveform.value.tx_loss == 1) return;
      const Node* timeline = pipeline.models.find(std::string(kTimelineModel));
      const Node* built = timeline ? timeline->find("params") : nullptr;
      if (!built) throw std::logic_error("the dechirped timeline has no params");
      Node timeline_model = *timeline;
      Node params = *built;
      params.set("tx_loss", config.waveform.value.tx_loss);
      timeline_model.set("params", params);
      pipeline.models.set(std::string(kTimelineModel), timeline_model);
    }

    // The timeline edits of the mode, and for fast time the phase-error IDs that the offset
    // moves. The frequency domain's IDs already carry the offset in the scenario, which gives
    // the phase error the same IDs (moving them again would offset them twice); it writes its
    // SRP Doppler instead.
    void edit_timeline(const ConfigData& config,
                       const DwellIdentity& identity,
                       scenario_detail::Pipeline& pipeline) {
      switch (config.mode) {
        case Mode::pulse_doppler:
        case Mode::sar:
          edit_pulse_timeline(config, identity, pipeline);
          if (frequency_domain(config))
            edit_doppler(config, identity, pipeline);
          else
            edit_phase_error(identity, pipeline);
          return;
        case Mode::fmcw:
          edit_ramp_timeline(config, pipeline);
          return;
      }
    }

    // The block size the pipeline of `config` is given: advanced.pulses_per_block, an upper
    // bound, at most the dwell's pulses (setup() checked it against its own pulses; a later
    // dwell may be shorter), or 0 for the memory planner's choice.
    std::int64_t block_pulses(const ConfigData& config) noexcept {
      return std::min(config.advanced.pulses_per_block, config.timing.value.pulses);
    }

    // A fast-time code shorter than capacity.max_chips gets a device table of max_chips chips,
    // so a longer code within it is applied in place. At the code's length nothing is written:
    // the model then reserves exactly its chips, as a scenario's waveform does. FMCW and the
    // frequency domain rebuild for every waveform change, and reserve nothing.
    void edit_waveform(const ConfigData& config, scenario_detail::Pipeline& pipeline) {
      if (config.mode == Mode::fmcw || frequency_domain(config)) return;
      const std::int64_t length = code_length(config.waveform);
      if (length == 0 || config.capacity.max_chips <= length) return;
      const Node* waveform = pipeline.models.find(std::string(kWaveformModel));
      const Node* built = waveform ? waveform->find("params") : nullptr;
      if (!built) throw std::logic_error("the scenario built no pulsed waveform");
      Node waveform_model = *waveform;
      Node params = *built;
      params.set("chip_capacity", config.capacity.max_chips);
      waveform_model.set("params", params);
      pipeline.models.set(std::string(kWaveformModel), waveform_model);
    }

    // Whether blocks hear earlier pulses: pulse-Doppler with history pulses (SAR has none).
    // The memory plan then needs an explicit block size, because a block's transmit rows
    // depend on where it starts.
    bool history_pulses(const ConfigData& config) {
      return config.mode != Mode::fmcw && config.timing.value.history_pulses > 0;
    }

    // The memory plan's block size: pulse-Doppler and SAR pass pulses_per_block (0: the
    // planner chooses; with a sea, 0 is 16 pulses; with history pulses, 0 is the block limit);
    // FMCW keeps the scenario's one block of all ramps, at most 512, unless pulses_per_block
    // sets it.
    std::int64_t planned_windows(const ConfigData& config) {
      // With a sea the blocks are the clutter's max_block_rows (sea_block).
      if (sea_scatters(config)) return sea_block(config);
      const std::int64_t authored = block_pulses(config);
      if (history_pulses(config) && authored == 0)
        return std::min<std::int64_t>(config.timing.value.pulses, block_limit(config));
      // With meshes, as in FMCW, the scenario's blocks of at most 512 pulses.
      if ((config.mode != Mode::fmcw && config.meshes.empty()) || authored > 0) return authored;
      std::int64_t limit = kMaximumBlockWindows;
      if (config.ramp.ddm()) {
        const auto tx = static_cast<std::int64_t>(
            std::max<std::size_t>(1, config.antenna.tx_offsets_body_m.size()));
        limit = scene::detail::ddm_block_windows(tx,
                                                 config.timing.value.pulses,
                                                 config.ramp.value.history_ramps,
                                                 kMaximumBlockWindows,
                                                 !config.meshes.empty());
      }
      return std::min(config.timing.value.pulses, limit);
    }

    // The largest block of a dwell, as the execution section splits it: pulses_per_block
    // windows (or min(pulses, block_limit) when the planner chooses), each with its history
    // rows.
    BlockShape block_shape(const ConfigData& config) {
      BlockShape shape;
      switch (config.mode) {
        case Mode::pulse_doppler:
        case Mode::sar: {
          const Timing& timing = config.timing.value;
          shape.windows = block_pulses(config) > 0
                              ? block_pulses(config)
                              : std::min<std::int64_t>(timing.pulses, block_limit(config));
          const std::int64_t history = timing.history_pulses > 0 ? timing.history_pulses + 1 : 0;
          shape.tx_rows = history > 0 ? shape.windows + history : 1;
          shape.samples = timing.samples;
          break;
        }
        case Mode::fmcw:
          // With history ramps a block also carries the earlier ramps its windows hear: at
          // most history_ramps of them, and never more rows than the dwell has ramps. The
          // runtime takes each block's exact rows from the timeline.
          shape.windows = planned_windows(config);
          shape.tx_rows = config.ramp.value.history_ramps > 0
                              ? std::min(sum(shape.windows, config.ramp.value.history_ramps),
                                         config.timing.value.pulses)
                              : 1;
          if (config.ramp.ddm())
            shape.tx_rows *= static_cast<std::int64_t>(
                std::max<std::size_t>(1, config.antenna.tx_offsets_body_m.size()));
          shape.samples = config.timing.value.samples;
          break;
      }
      shape.channels = config.antenna.has_array
                           ? static_cast<std::int64_t>(config.antenna.rx_offsets_body_m.size())
                           : 1;
      shape.legs = product(product(shape.windows, shape.tx_rows), shape.channels);
      return shape;
    }

    const PathMapping kRadarPaths[] = {
        {"$.radar.id", "advanced.radar_id"},
        {"$.radar.collection_id", "timing.collection_id"},
        {"$.radar.first_window", "timing.first_window"},
        {"$.radar.carrier_hz", "waveform.carrier_hz"},
        {"$.radar.peak_power_w", "waveform.peak_power_w"},
        {"$.radar.tx_antenna", "antenna.transmit"},
        {"$.radar.rx_antenna", "antenna.receive"},
        {"$.radar.nominal_rx_jones", "antenna.nominal_rx_jones"},
        {"$.radar.array.rx_offsets_body_m", "antenna.array.rx_offsets_body_m"},
        {"$.radar.array.tx_offsets_body_m", "antenna.array.tx_offset_body_m"},
        {"$.radar.receiver", "receiver"},
        {"$.radar.propagation", "advanced.propagation"},
        {"$.radar.synthesis", "advanced.synthesis"}};

    const PathMapping kPulsePaths[] = {{"$.radar.waveform", "waveform"},
                                       {"$.radar.pulses", "timing.pulses"},
                                       {"$.radar.prf_hz", "timing.prf_hz"},
                                       {"$.radar.samples", "timing.samples"},
                                       {"$.radar.sample_rate_hz", "timing.sample_rate_hz"},
                                       {"$.radar.sample_delay_s", "timing.sample_delay_s"},
                                       {"$.radar.history_pulses", "timing.history_pulses"},
                                       {"$.radar.transmission_ids", "timing.transmission_ids"}};

    const PathMapping kRampPaths[] = {{"$.radar.ramp", "ramp"},
                                      {"$.radar.pulses", "timing.pulses"},
                                      {"$.radar.prf_hz", "timing.prf_hz"},
                                      {"$.radar.samples", "timing.samples"},
                                      {"$.radar.sample_rate_hz", "timing.sample_rate_hz"},
                                      {"$.radar.sample_delay_s", "timing.sample_delay_s"}};

    // SAR in the frequency domain: its own part.
    const PathMapping kFrequencyPaths[] = {
        {"$.radar.frequency_step_hz", "sar.frequency_step_hz"},
        {"$.processing.image.center_m", "sar.scene_reference_m"},
        {"$.processing.image.delay_support_s", "sar.delay_support_s"}};

    // Several transmit antennas set the scenario's transmit offsets from their own field.
    const PathMapping kTransmitPaths[] = {
        {"$.radar.array.tx_offsets_body_m", "antenna.array.tx_offsets_body_m"}};

    // The typed parts that set the mode's own radar keys.
    std::span<const PathMapping> mode_paths(Mode mode) {
      switch (mode) {
        case Mode::pulse_doppler:
        case Mode::sar:
          return kPulsePaths;
        case Mode::fmcw:
          return kRampPaths;
      }
      return {};
    }

    // ---------------------------------------------------------------------------------------
    // The motion models: the scenario's `kinematics` section, model i named m<i> (its entity
    // ID the scenario's: the largest platform entity ID plus 1 + i), then, in the plain scene,
    // one sampled body k<j> per trajectory target.

    std::string motion_name(std::size_t index) { return "m" + std::to_string(index); }
    std::string knot_body_name(std::size_t index) { return "k" + std::to_string(index); }

    // A sampled model's keys: its knots on their own reference epoch.
    ParamTree sampled_entry(const TrajectoryData& path) {
      ParamTree entry = object({{"type", "sampled"},
                                {"epoch_gps_ns", path.reference.gps_ns},
                                {"times_s", reals(path.times_s)},
                                {"positions_m", rows(path.position_m, vec3)}});
      if (!path.velocity_m_s.empty()) entry.set("velocities_m_s", rows(path.velocity_m_s, vec3));
      if (!path.attitude.empty()) entry.set("attitudes", rows(path.attitude, quat));
      return entry;
    }

    // An oscillation's terms of one component, with the amplitude key of its unit.
    ParamTree sinusoids(const std::vector<Sinusoid>& terms, const char* amplitude) {
      ParamTree list = ParamTree::list();
      for (const Sinusoid& term : terms)
        list.push(object({{amplitude, term.amplitude},
                          {"period_s", term.period_s},
                          {"phase_rad", term.phase_rad}}));
      return list;
    }

    // The keys of one motion model as the scenario's `kinematics` entry: the fields its kind
    // reads, and its reference epoch when it is not the dwell's own (the scenario's default).
    ParamTree motion_entry(const MotionData& motion, const DwellIdentity& identity) {
      const MotionModel& m = motion.value;
      ParamTree entry = ParamTree::object();
      switch (m.kind) {
        case MotionKind::linear:
          entry = object({{"type", "linear"},
                          {"position_m", vec3(m.position_m)},
                          {"velocity_m_s", vec3(m.velocity_m_s)},
                          {"attitude", quat(m.attitude)}});
          break;
        case MotionKind::track: {
          static constexpr const char* kKinds[] = {"stationary",
                                                   "constant_velocity",
                                                   "constant_turn_rate",
                                                   "serpentine"};
          entry = object({{"type", "track"},
                          {"kind", kKinds[static_cast<int>(m.track)]},
                          {"position_m", vec3(m.position_m)},
                          {"heading_rad", m.heading_rad}});
          if (m.track != TrackKind::stationary) entry.set("speed_m_s", m.speed_m_s);
          if (m.track == TrackKind::constant_turn_rate)
            entry.set("turn_rate_rad_s", m.turn_rate_rad_s);
          if (m.track == TrackKind::serpentine) {
            entry.set("lateral_amplitude_m", m.lateral_amplitude_m);
            entry.set("wavelength_m", m.wavelength_m);
            entry.set("phase_rad", m.phase_rad);
          }
          break;
        }
        case MotionKind::oscillation: {
          entry = object({{"type", "oscillation"}});
          if (m.base) entry.set("base", motion_name(*m.base));
          static constexpr const char* kNames[] =
              {"surge", "sway", "heave", "roll", "pitch", "yaw"};
          for (std::size_t component = 0; component < 6; ++component)
            if (!motion.terms[component].empty())
              entry.set(kNames[component],
                        sinusoids(motion.terms[component],
                                  component < 3 ? "amplitude_m" : "amplitude_rad"));
          break;
        }
        case MotionKind::sampled:
          return sampled_entry(motion.trajectory);
        case MotionKind::seakeeping:
          // No reference: the model's table is anchored to each collection.
          return seakeeping_entry(motion);
      }
      const Epoch reference = motion_reference(motion, identity);
      if (reference.gps_ns != identity.epoch.gps_ns)
        entry.set("reference_epoch_gps_ns", reference.gps_ns);
      return entry;
    }

    // Whether the dwell reads the sea: its clutter, a mesh scene tracing it, or a seakeeping
    // model the dwell evaluates. A sea without clutter that only unevaluated seakeeping models
    // would read (the trajectory form, a ship that nothing rides) is left out of the scenario,
    // as the pipeline would leave it out.
    bool sea_read(const ConfigData& config) {
      if (!config.sea) return false;
      if (config.sea->value.clutter) return true;
      if (config.mesh_scene && config.mesh_scene->surface == MeshSurface::sea) return true;
      for (std::size_t i = 0; i < config.motions.size(); ++i)
        if (config.motions[i].value.kind == MotionKind::seakeeping && motion_queried(config, i))
          return true;
      return false;
    }

    // The scenario's `kinematics` section with every motion model, or nothing without any. A
    // seakeeping model the dwell does not evaluate is written as a still linear model in its
    // place (the scenario refuses one without the sea, and the trajectory form leaves an unbound
    // body out of the pipeline anyway), so the models keep their names and entity IDs.
    void motion_section(const ConfigData& config, const DwellIdentity& identity, ParamTree& root) {
      if (config.motions.empty()) return;
      ParamTree section = ParamTree::object();
      for (std::size_t i = 0; i < config.motions.size(); ++i) {
        const bool unread =
            config.motions[i].value.kind == MotionKind::seakeeping && !motion_queried(config, i);
        section.set(
            motion_name(i),
            unread ? object({{"type", "linear"}}) : motion_entry(config.motions[i], identity));
      }
      root.set("kinematics", std::move(section));
    }

    // ---------------------------------------------------------------------------------------
    // The geometry: one monostatic platform, or a transmitter and a receiver on two platforms
    // (bistatic), each static at the origin, on its sampled trajectory, or on a motion model:
    // a linear model as the scenario's own platform keys, a track or an oscillation as the
    // platform's `kinematics`.

    // The scenario's platform names of the bistatic roles. They never reach the pipeline,
    // whose models are always `platform` (the transmitter) and `receiver_platform`.
    constexpr const char* kTransmitterName = "transmitter";
    constexpr const char* kReceiverName = "receiver";

    // One platform's scenario keys: its entity ID and its motion model, if any. A platform on
    // knots in the frequency domain stands at its first pulse's position (`first`): the
    // scenario checks its platform against the scene reference point before the sampled model
    // replaces it.
    ParamTree platform_keys(const ConfigData& config,
                            const PlatformData& platform,
                            const std::optional<Vec3>& first = std::nullopt) {
      ParamTree keys = object({{"entity_id", platform.entity_id}});
      if (first) keys.set("position_m", vec3(*first));
      if (!platform.motion) return keys;
      const MotionModel& model = config.motions[*platform.motion].value;
      if (model.kind == MotionKind::linear) {
        keys.set("position_m", vec3(model.position_m));
        keys.set("velocity_m_s", vec3(model.velocity_m_s));
        keys.set("attitude", quat(model.attitude));
      } else {
        keys.set("kinematics", motion_name(*platform.motion));
      }
      return keys;
    }

    // The scenario's `platform` (monostatic), or its `platforms` with the radar's
    // `transmitter` and `receivers` roles (bistatic). In the frequency domain a platform on
    // knots is written at its first pulse's position. When the knots do not cover that pulse
    // (setup() without targets in the configuration takes such knots, except with terrain whose
    // clutter derives its patch spacing or visibility interval from the platform's poses: an
    // update may follow, and execute() refuses the dwell with the coverage refusal before it
    // runs) it is written at its first knot, or 1 m above it when that knot is on the scene
    // reference point, so the scenario's check of the platform against the scene reference point
    // does not refuse the setup.
    void geometry_sections(const ConfigData& config,
                           const DwellIdentity& identity,
                           ParamTree& root,
                           ParamTree& radar) {
      if (!config.receiver_platform) {
        std::optional<Vec3> first;
        if (frequency_domain(config) && !config.platform.trajectory.times_s.empty()) {
          std::vector<FdPose> poses;
          std::size_t outside = 0;
          if (is_ok(fd_platform_poses(config, identity, poses, outside)) && !poses.empty()) {
            first = poses.front().position_m;
          } else {
            first = config.platform.trajectory.position_m.front();
            if (*first == config.sar.scene_reference_m) (*first)[2] += 1.0;
          }
        }
        root.set("platform", platform_keys(config, config.platform, first));
        return;
      }
      root.set("platforms",
               object({{kTransmitterName, platform_keys(config, config.platform)},
                       {kReceiverName, platform_keys(config, *config.receiver_platform)}}));
      radar.set("transmitter", object({{"platform", kTransmitterName}}));
      radar.set("receivers", ParamTree::list({object({{"platform", kReceiverName}})}));
    }

    // One platform model on its sampled trajectory, in place of the scenario's static one.
    void sample_platform(const ConfigData& config,
                         const PlatformData& platform,
                         std::string_view model,
                         scenario_detail::Pipeline& pipeline) {
      const TrajectoryData& path = platform.trajectory;
      if (path.times_s.empty()) return;
      Node params = Node::map();
      params.set("entity_id", platform.entity_id);
      params.set("epoch_gps_ns", path.reference.gps_ns);
      params.set("times_s", node_reals(path.times_s));
      params.set("positions_m", node_vec3_rows(path.position_m));
      if (!path.velocity_m_s.empty())
        params.set("velocities_m_s", node_vec3_rows(path.velocity_m_s));
      if (!path.attitude.empty()) {
        Node attitudes = Node::list();
        for (const Quat& q : path.attitude) attitudes.push(Node::list({q[0], q[1], q[2], q[3]}));
        params.set("attitudes", attitudes);
      }
      params.set("knot_capacity", knot_capacity(config));
      pipeline.model(std::string(model), "curf.simulation.platform.sampled", params);
    }

    // A platform on a linear motion model takes the scenario's reference, the dwell's epoch;
    // its motion reference (the first dwell's start, or the model's own) replaces it when the
    // two differ, so a pipeline built for a later dwell continues the motion. A track or an
    // oscillation carries its reference in its `kinematics` entry (motion_entry).
    void pin_platform(const ConfigData& config,
                      const PlatformData& platform,
                      const DwellIdentity& identity,
                      std::string_view model,
                      scenario_detail::Pipeline& pipeline) {
      if (!platform.motion) return;
      const MotionData& motion = config.motions[*platform.motion];
      const Epoch reference = motion_reference(motion, identity);
      if (motion.value.kind != MotionKind::linear || reference.gps_ns == identity.epoch.gps_ns)
        return;
      const Node* built = pipeline.models.find(std::string(model));
      if (built == nullptr || built->find("params") == nullptr)
        throw std::logic_error("the scenario built no platform model");
      Node edited = *built;
      Node params = *edited.find("params");
      params.set("reference_epoch_gps_ns", reference.gps_ns);
      edited.set("params", params);
      pipeline.models.set(std::string(model), edited);
    }

    // Each platform with knots on its sampled trajectory, and each on a linear motion model
    // with its reference pinned: the monostatic platform or the transmitter (`platform`) and
    // the receiver (`receiver_platform`).
    void edit_platform(const ConfigData& config,
                       const DwellIdentity& identity,
                       scenario_detail::Pipeline& pipeline) {
      sample_platform(config, config.platform, kPlatformModel, pipeline);
      pin_platform(config, config.platform, identity, kPlatformModel, pipeline);
      if (config.receiver_platform) {
        sample_platform(config, *config.receiver_platform, kReceiverPlatformModel, pipeline);
        pin_platform(config, *config.receiver_platform, identity, kReceiverPlatformModel, pipeline);
      }
    }

    // ---------------------------------------------------------------------------------------
    // Scene content. Each kind of content says whether a configuration has it, writes its
    // scenario section, edits what the builders made of it for the dwell's identity, states the
    // work its scatter mechanism can produce in one block, lists the typed parts that set its
    // scenario keys, says whether it supports the bistatic geometry (check_combination refuses
    // a present content that does not, naming `path`), names the typed part that sets it, and
    // lists the pipeline paths of its models' params with the typed parts they come from
    // (typed_pipeline_path). A new kind of content is one more entry of kContents.

    struct Content {
      bool (*present)(const ConfigData& config);
      // `targets_in` is read by the points only (TargetsIn::arrays).
      void (*scenario)(const ConfigData& config,
                       const DwellIdentity& identity,
                       ParamTree& root,
                       TargetsIn targets_in);
      void (*edit)(const ConfigData& config,
                   const DwellIdentity& identity,
                   scenario_detail::Pipeline& pipeline,
                   TargetsIn targets_in);
      WorkNeed (*work)(const ConfigData& config, const BlockShape& shape);
      std::span<const PathMapping> paths;
      bool bistatic;     // whether the bistatic geometry supports it
      const char* path;  // the typed part that sets it
      // The pipeline paths of its models' params, for the composer's refusals at configure.
      std::span<const PathMapping> model_paths;
      // Why its models cannot run a second dwell (every dwell after the first is then built
      // anew), or null when they can.
      const char* rearm_blocker;
      // The typed field a refusal message of its models names, or empty; null when its models'
      // refusals carry their field in the pipeline path.
      std::string (*field)(std::string_view message);
    };

    // Point targets: present whenever the point mechanism is bound (points_bound), since the
    // scene keeps its target slots (and one knot) when there is no target.
    bool points_present(const ConfigData& config) { return points_bound(config); }

    // A target's scattering keys as the scenario writes them.
    template <class Target>
    ParamTree target_row(const Target& t, const Vec3& position) {
      ParamTree row = object({{"id", t.id},
                              {"position_m", vec3(position)},
                              {"rcs_sqm", t.rcs_sqm},
                              {"fluctuation", kFluctuations[static_cast<int>(t.fluctuation)]},
                              {"coefficient", pair(t.coefficient)}});
      if (t.silhouette_area_m2)
        row.set("forward_scatter", object({{"silhouette_area_m2", *t.silhouette_area_m2}}));
      return row;
    }

    // The scenario's `scene`, in one of two forms (plain_scene):
    // - the trajectory form: the targets are listed in the scene frame at the origin, so the
    //   scenario builds the RCS models (forward scatter included) for them; the edit replaces
    //   the scene's plain target list with its trajectory form;
    // - the plain form: each trajectory target rides its own sampled body k<j> (its knots, the
    //   target at the body's origin), listed first, then the plain targets with their position,
    //   velocity and body m<i>, as the scenario's own scene.
    void points_scenario(const ConfigData& config,
                         const DwellIdentity& /*identity*/,
                         ParamTree& root,
                         TargetsIn targets_in) {
      const TargetsData& targets = config.targets;
      const bool plain = plain_scene(config);
      // With the targets as arrays (the trajectory form only) the scenario lists only the
      // forward-scatter targets: the RCS model keeps their IDs and areas, and the scene takes
      // every target after prepare.
      const bool arrays = targets_in == TargetsIn::arrays && !plain;
      ParamTree target_list = ParamTree::list();
      for (std::size_t j = 0; j < targets.targets.size(); ++j) {
        if (arrays && !targets.targets[j].value.silhouette_area_m2) continue;
        ParamTree row = target_row(targets.targets[j].value, Vec3{0.0, 0.0, 0.0});
        if (plain) row.set("kinematics", knot_body_name(j));
        target_list.push(std::move(row));
      }
      for (const PlainTarget& t : targets.plain) {
        ParamTree row = target_row(t, t.position_m);
        row.set("velocity_m_s", vec3(t.velocity_m_s));
        if (t.body) row.set("kinematics", motion_name(*t.body));
        target_list.push(std::move(row));
      }
      // The scenario needs a target; a dwell without a listed target gets a placeholder that
      // the scene edit removes again.
      if (target_list.size() == 0 && !plain)
        target_list.push(object({{"id", 1}, {"position_m", ParamTree::list({0.0, 0.0, 0.0})}}));
      if (plain && !targets.targets.empty()) {
        if (root.find("kinematics") == nullptr) root.set("kinematics", ParamTree::object());
        ParamTree* section = root.find("kinematics");
        for (std::size_t j = 0; j < targets.targets.size(); ++j) {
          TrajectoryData path;
          path.reference = targets.reference;
          path.times_s = targets.times_s;
          path.position_m = targets.targets[j].position_m;
          path.velocity_m_s = targets.targets[j].velocity_m_s;
          ParamTree entry = sampled_entry(path);
          entry.set("knot_capacity", knot_capacity(config));
          section->set(knot_body_name(j), std::move(entry));
        }
      }
      const auto listed = static_cast<std::int64_t>(target_list.size());
      ParamTree scene = ParamTree::object();
      scene.set("targets", std::move(target_list));
      scene.set("target_capacity", std::max(config.scene.max_targets, listed));
      scene.set("rcs_seed", config.scene.rcs_seed);
      root.set("scene", std::move(scene));
    }

    // The plain form keeps the scene the scenario built, with its anchor (the epoch of every
    // target's position) pinned to the motion origin, so a pipeline built for a later dwell
    // continues the targets' motion.
    void plain_points_edit(const DwellIdentity& identity, scenario_detail::Pipeline& pipeline) {
      const Epoch anchor = identity.motion_origin.value_or(identity.epoch);
      if (anchor.gps_ns == identity.epoch.gps_ns) return;
      const Node* built = pipeline.models.find(std::string(kSceneModel));
      if (built == nullptr || built->find("params") == nullptr)
        throw std::logic_error("the scenario built no point scene");
      Node scene = *built;
      Node scene_params = *scene.find("params");
      scene_params.set("epoch_gps_ns", anchor.gps_ns);
      scene.set("params", scene_params);
      pipeline.models.set(std::string(kSceneModel), scene);
    }

    // The body models (kinematics_<name>) no model binds any more, which the composer would
    // refuse as unused: in the trajectory form, every body that is not the base of a platform's
    // oscillation or seakeeping model (a platform's own model is a copy, `platform` or
    // `receiver_platform`), and then a sea without clutter that only those bodies read.
    void drop_unbound_bodies(scenario_detail::Pipeline& pipeline) {
      for (bool dropped = true; dropped;) {
        dropped = false;
        std::vector<std::string> bound;
        for (const auto& [name, model] : pipeline.models.entries())
          if (const Node* slots = model.find("models"))
            for (const auto& [slot, value] : slots->entries()) {
              if (value.kind() == Node::Kind::string) bound.push_back(value.string());
              if (value.kind() == Node::Kind::list)
                for (const Node& item : value.items()) bound.push_back(item.string());
            }
        Node kept = Node::map();
        for (const auto& [name, model] : pipeline.models.entries()) {
          const bool unbound = (name.starts_with("kinematics_") || name == kSeaModel) &&
                               std::find(bound.begin(), bound.end(), name) == bound.end();
          if (unbound)
            dropped = true;
          else
            kept.set(name, model);
        }
        pipeline.models = kept;
      }
    }

    // The trajectory form: the scene's trajectory targets on their shared knot grid,
    // interpolated on the device; a target-free scene keeps its slots and one knot. The scene
    // model keeps whatever else the builder set; its plain target list and their anchor are
    // replaced by the trajectory, and the motion models the builder bound to it as bodies are
    // unbound (trajectory targets ride none; the models stay for the platforms).
    void points_edit(const ConfigData& config,
                     const DwellIdentity& identity,
                     scenario_detail::Pipeline& pipeline,
                     TargetsIn targets_in) {
      if (plain_scene(config)) {
        plain_points_edit(identity, pipeline);
        return;
      }
      // With the targets as arrays the scene is configured target-free (its slots, the
      // targets' knot epoch and one knot) and takes them after prepare.
      const TargetsData& targets = config.targets;
      const bool listed = targets_in == TargetsIn::tree && !targets.targets.empty();
      Node trajectory = Node::map();
      trajectory.set("epoch_gps_ns", targets.reference.gps_ns);
      trajectory.set("times_s", listed ? node_reals(scene_times(targets)) : Node::list({0.0}));
      trajectory.set("knot_capacity", knot_capacity(config));
      if (listed) {
        Node rows = Node::list();
        for (const TargetData& data : targets.targets) {
          const TargetTrajectory& t = data.value;
          Node& row = rows.push(Node::map());
          row.set("id", t.id);
          row.set("rcs_sqm", t.rcs_sqm);
          row.set("fluctuation_model", kFluctuations[static_cast<int>(t.fluctuation)]);
          row.set("coefficient", Node::list({t.coefficient[0], t.coefficient[1]}));
          row.set("positions_m", node_vec3_rows(data.position_m));
          if (!data.velocity_m_s.empty())
            row.set("velocities_m_s", node_vec3_rows(data.velocity_m_s));
        }
        trajectory.set("targets", rows);
      }
      const Node* built = pipeline.models.find(std::string(kSceneModel));
      if (!built) throw std::logic_error("the scenario built no point scene");
      Node scene = *built;
      Node scene_params = without(*scene.find("params"), {"epoch_gps_ns", "targets"});
      scene_params.set("target_capacity", config.scene.max_targets);
      scene_params.set("trajectory", trajectory);
      scene.set("params", scene_params);
      if (const Node* slots = scene.find("models")) {
        const Node unbound = without(*slots, {"kinematics"});
        scene = without(scene, {"models"});
        if (!unbound.entries().empty()) scene.set("models", unbound);
      }
      pipeline.models.set(std::string(kSceneModel), scene);
      drop_unbound_bodies(pipeline);
    }

    // Every target slot in every window of a block, as the scenario sizes clutter.
    WorkNeed points_work(const ConfigData& config, const BlockShape& shape) {
      const std::int64_t carriers =
          product(std::max<std::int64_t>(config.scene.max_targets, 1), shape.legs);
      return {carriers, product(carriers, 8 * std::max<std::int64_t>(8, shape.channels))};
    }

    const PathMapping kPointPaths[] = {{"$.scene.targets", "targets.targets"},
                                       {"$.scene.rcs_seed", "scene.rcs_seed"},
                                       {"$.scene.target_capacity", "scene.max_targets"}};

    // Land clutter: present when configured. The scenario's `clutter` section builds the model
    // `clutter` (curf.land_clutter.clutter, bound to the timeline and the waveform) and adds
    // it to the scatter stage's mechanisms after the points.
    bool clutter_present(const ConfigData& config) { return config.clutter.has_value(); }

    void clutter_scenario(const ConfigData& config,
                          const DwellIdentity& /*identity*/,
                          ParamTree& root,
                          TargetsIn /*targets_in*/) {
      // NOLINTNEXTLINE(bugprone-unchecked-optional-access): called only when present
      root.set("clutter", clutter_section(*config.clutter, false));
    }

    // The clutter keeps the internal-motion clock it took when it was bound, and a re-arm keeps
    // it: a re-armed dwell's clock starts at the first dwell after setup(). A pipeline built
    // for a later dwell (its own epoch) pins the clock there too, so the dwell is the same
    // either way; at that first dwell's own epoch the model's default is the same value and
    // nothing is written.
    void clutter_edit(const ConfigData& /*config*/,
                      const DwellIdentity& identity,
                      scenario_detail::Pipeline& pipeline,
                      TargetsIn /*targets_in*/) {
      if (!identity.motion_origin || identity.motion_origin->gps_ns == identity.epoch.gps_ns)
        return;
      const Node* built = pipeline.models.find(std::string(kClutterModel));
      if (built == nullptr || built->find("params") == nullptr)
        throw std::logic_error("the scenario built no clutter model");
      Node model = *built;
      Node params = *model.find("params");
      params.set("motion_reference_epoch_gps_ns", identity.motion_origin->gps_ns);
      model.set("params", params);
      pipeline.models.set(std::string(kClutterModel), model);
    }

    // Every patch with every transmit row of every window and channel, as the scenario sizes
    // clutter: max_patches carriers per leg, 8 max(8, channels) bytes each. With history ramps
    // the scenario counts windows plus history ramps as the transmit rows of an FMCW block,
    // for the targets as well as the patches, where block_shape counts the windows (the rows
    // the block holds): the patches are counted on the scenario's rows, and so are the target
    // slots' rows that points_work leaves out, and so are the direct path's rows that
    // work_limits leaves out, so with clutter the limits admit what the scenario admits.
    // (Without clutter the targets and the direct path keep the rows the block holds.)
    WorkNeed clutter_work(const ConfigData& config, const BlockShape& shape) {
      // NOLINTNEXTLINE(bugprone-unchecked-optional-access): called only when present
      std::int64_t carriers = product(config.clutter->max_patches, shape.legs);
      std::int64_t direct_bytes = 0;
      if (config.mode == Mode::fmcw && config.ramp.value.history_ramps > 0) {
        const std::int64_t rows = sum(shape.windows, config.ramp.value.history_ramps);
        const std::int64_t legs = product(product(shape.windows, rows), shape.channels);
        const std::int64_t extra = legs - std::min(legs, shape.legs);
        const std::int64_t slots = std::max<std::int64_t>(config.scene.max_targets, 1);
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access): called only when present
        carriers = sum(product(config.clutter->max_patches, legs), product(slots, extra));
        if (config.advanced.synthesis.direct_path) {
          carriers = sum(carriers, extra);
          direct_bytes = product(extra, product(8, shape.samples));
        }
      }
      return {carriers,
              sum(product(carriers, 8 * std::max<std::int64_t>(8, shape.channels)), direct_bytes)};
    }

    const PathMapping kClutterPaths[] = {{"$.clutter", "clutter"}};
    const PathMapping kClutterModelPaths[] = {{"$.models.clutter.params", "clutter"}};

    // Terrain: present when configured. The scenario's `terrain` section builds the models
    // `terrain` (curf.terrain.surface) and `terrain_clutter` (curf.terrain.clutter, bound
    // to the surface, the timeline, the waveform and the platform) and adds the clutter to the
    // scatter stage's mechanisms after the points (alone without targets).
    bool terrain_present(const ConfigData& config) { return config.terrain.has_value(); }

    void terrain_scenario(const ConfigData& config,
                          const DwellIdentity& /*identity*/,
                          ParamTree& root,
                          TargetsIn /*targets_in*/) {
      // NOLINTNEXTLINE(bugprone-unchecked-optional-access): called only when present
      root.set("terrain", terrain_section(*config.terrain));
    }

    // The vegetation motion clock starts at the timeline's collection epoch unless the clutter's
    // motion_reference_epoch_gps_ns sets it. A pipeline built for a later dwell (every terrain
    // dwell after the first) sets it to the first dwell's start, so the motion continues; at
    // that first dwell's own epoch the default is the same value and nothing is written.
    void terrain_edit(const ConfigData& /*config*/,
                      const DwellIdentity& identity,
                      scenario_detail::Pipeline& pipeline,
                      TargetsIn /*targets_in*/) {
      if (!identity.motion_origin || identity.motion_origin->gps_ns == identity.epoch.gps_ns)
        return;
      const Node* built = pipeline.models.find(std::string(kTerrainClutterModel));
      if (built == nullptr || built->find("params") == nullptr)
        throw std::logic_error("the scenario built no terrain clutter model");
      Node model = *built;
      Node params = *model.find("params");
      params.set("motion_reference_epoch_gps_ns", identity.motion_origin->gps_ns);
      model.set("params", params);
      pipeline.models.set(std::string(kTerrainClutterModel), model);
    }

    // As the scenario bounds terrain: the scatter stage's int32 carrier capacity per transmit
    // row of every window and channel, 8 max(8, channels) bytes each. The clutter's own count
    // depends on its automatic spacing and the generated layers, which only the model knows.
    WorkNeed terrain_work(const ConfigData& /*config*/, const BlockShape& shape) {
      const std::int64_t carriers = product(std::numeric_limits<std::int32_t>::max(), shape.legs);
      return {carriers, product(carriers, 8 * std::max<std::int64_t>(8, shape.channels))};
    }

    // The terrain models name their key in the message ("terrain clutter region must ...").
    std::string terrain_message_field(std::string_view message) {
      return terrain_field(message, "");
    }

    const PathMapping kTerrainPaths[] = {{"$.terrain.surface", "terrain.surface"},
                                         {"$.terrain.clutter", "terrain.clutter"},
                                         {"$.terrain", "terrain"}};
    const PathMapping kTerrainModelPaths[] = {
        {"$.models.terrain_clutter.params", "terrain.clutter"},
        {"$.models.terrain_clutter", "terrain.clutter"},
        {"$.models.terrain.params", "terrain.surface"},
        {"$.models.terrain", "terrain.surface"}};

    // The sea: present when configured. The scenario's `sea` section builds the models `sea`
    // (curf.ocean_surface.sea) and, with its clutter, `ocean` (curf.sea_clutter.ocean,
    // bound to the sea), which runs in its own scatter stage sea_scatter (on synthesize.carrier
    // without targets, else carrier_1 after the points' scatter); a sea without clutter is a
    // surface that seakeeping models and the mesh scene read. The surface's time origin is a key of
    // the section (sea_section): a pipeline built for a later dwell writes the first dwell's start
    // there, so the waves continue; the clutter's clock is GPS time itself, so nothing else is
    // pinned.
    bool sea_present(const ConfigData& config) { return config.sea.has_value(); }

    void sea_scenario(const ConfigData& config,
                      const DwellIdentity& identity,
                      ParamTree& root,
                      TargetsIn /*targets_in*/) {
      if (!sea_read(config)) return;
      // NOLINTNEXTLINE(bugprone-unchecked-optional-access): called only when present
      root.set("sea", sea_section(*config.sea, identity.epoch, identity.motion_origin));
    }

    void sea_edit(const ConfigData& /*config*/,
                  const DwellIdentity& /*identity*/,
                  scenario_detail::Pipeline& /*pipeline*/,
                  TargetsIn /*targets_in*/) {}

    // As the scenario bounds the sea clutter: sea_scatter's int32 carrier capacity per
    // transmit row of every window and channel, 8 max(8, channels) bytes each. The clutter's own
    // count (three per patch plus the breaker pool) needs its patch layout.
    WorkNeed sea_work(const ConfigData& config, const BlockShape& shape) {
      if (!sea_scatters(config)) return {};
      const std::int64_t carriers = product(std::numeric_limits<std::int32_t>::max(), shape.legs);
      return {carriers, product(carriers, 8 * std::max<std::int64_t>(8, shape.channels))};
    }

    // The sea models name their key in the message ("sea clutter patch_spacing_m must ...").
    std::string sea_message_field(std::string_view message) { return sea_field(message, ""); }

    const PathMapping kSeaPaths[] = {{"$.sea.surface", "sea.surface"},
                                     {"$.sea.clutter", "sea.clutter"},
                                     {"$.sea", "sea"}};
    const PathMapping kSeaModelPaths[] = {{"$.models.ocean.params", "sea.clutter"},
                                          {"$.models.ocean", "sea.clutter"},
                                          {"$.models.sea.params", "sea.surface"},
                                          {"$.models.sea", "sea.surface"}};

    // Meshes: present when configured. The scenario's `meshes` and `mesh_scene` sections build
    // per mesh its pose, the model mesh_m<i> and its mechanism mesh_m<i>_po or _sbr, and the
    // scene mechanism mesh_scene; the mechanisms join `scatter` when no other mechanism runs (no
    // targets, land clutter, terrain or sea clutter), and otherwise run in `mesh_scatter`, which
    // feeds the synthesis port after scatter's and sea_scatter's. The terrain objects
    // and the sea's hulls are keys of those sections (terrain_section, sea_section).
    bool meshes_present(const ConfigData& config) { return !config.meshes.empty(); }

    // Meshes whose models cannot restart: any mesh but a scatterer table (whose mechanism
    // selects the next collection's bin at its start), or a mesh_scene.
    bool meshes_block_rearm(const ConfigData& config) {
      return config.mesh_scene.has_value() ||
             std::any_of(config.meshes.begin(), config.meshes.end(), [](const MeshData& mesh) {
               return mesh.value.scattering.method != MeshMethod::table;
             });
    }

    void meshes_scenario(const ConfigData& config,
                         const DwellIdentity& /*identity*/,
                         ParamTree& root,
                         TargetsIn /*targets_in*/) {
      mesh_sections(config, root);
    }

    // A mesh's own linear motion is referenced to the dwell's epoch, as the scenario writes it;
    // a pipeline built for a later dwell references it to the first dwell's start, so the mesh
    // continues its motion. A mesh on a motion model takes the model's reference (motion_entry).
    void meshes_edit(const ConfigData& config,
                     const DwellIdentity& identity,
                     scenario_detail::Pipeline& pipeline,
                     TargetsIn /*targets_in*/) {
      if (!identity.motion_origin || identity.motion_origin->gps_ns == identity.epoch.gps_ns)
        return;
      for (std::size_t i = 0; i < config.meshes.size(); ++i) {
        const Mesh& mesh = config.meshes[i].value;
        if (mesh.kinematics || mesh.placement) continue;
        const std::string name = "mesh_m" + std::to_string(i) + "_motion";
        const Node* built = pipeline.models.find(name);
        if (built == nullptr || built->find("params") == nullptr)
          throw std::logic_error("the scenario built no mesh motion model");
        Node model = *built;
        Node params = *model.find("params");
        params.set("reference_epoch_gps_ns", identity.motion_origin->gps_ns);
        model.set("params", params);
        pipeline.models.set(name, model);
      }
    }

    // As the scenario bounds the meshes: the scatter stage's int32 carrier capacity per transmit
    // row of every window and channel, once for the stage that binds the mesh mechanisms. Their
    // own counts (tiles, diffuse points, path slots) need the loaded and tiled meshes.
    WorkNeed meshes_work(const ConfigData& config, const BlockShape& shape) {
      const bool scatter =
          std::any_of(config.meshes.begin(), config.meshes.end(), [](const MeshData& m) {
            return m.value.scattering.method != MeshMethod::none;
          });
      if (!scatter) return {};
      const std::int64_t carriers = product(std::numeric_limits<std::int32_t>::max(), shape.legs);
      return {carriers, product(carriers, 8 * std::max<std::int64_t>(8, shape.channels))};
    }

    // The vessel wakes: present when configured. The scenario's `wakes` section builds the model
    // `wake` (curf.wake.vessels, bound to the sea, the timeline and the vessels' meshes) and
    // binds it as the sea clutter's sea (and as the sea a mesh scene traces). The wake has no
    // clock key. Film, bubble and foam sampling covers the consumer's required reach. Kelvin
    // waves restart with each rebuilt pipeline. See docs/reference/simulation/simulator-config.md.
    // The wake model adds no scattering carriers of its own.
    bool wakes_present(const ConfigData& config) { return config.wakes.has_value(); }

    void wakes_scenario(const ConfigData& config,
                        const DwellIdentity& /*identity*/,
                        ParamTree& root,
                        TargetsIn /*targets_in*/) {
      // NOLINTNEXTLINE(bugprone-unchecked-optional-access): called only when present
      root.set("wakes", wakes_section(*config.wakes));
    }

    void wakes_edit(const ConfigData& /*config*/,
                    const DwellIdentity& /*identity*/,
                    scenario_detail::Pipeline& /*pipeline*/,
                    TargetsIn /*targets_in*/) {}

    WorkNeed wakes_work(const ConfigData& /*config*/, const BlockShape& /*shape*/) { return {}; }

    // The wake model names its key in the message ("curf.wake.vessels max_age_s must ...");
    // a vessel's message names no vessel, so the pipeline path gives it.
    std::string wakes_message_field(std::string_view message) {
      std::string field = wake_field(message, "");
      return field == "wakes.vessels" ? std::string() : field;
    }

    const PathMapping kWakePaths[] = {{"$.wakes", "wakes"}};
    const PathMapping kWakeModelPaths[] = {{"$.models.wake.params", "wakes"},
                                           {"$.models.wake", "wakes"}};

    // The bistatic scatter stage supports point targets only. No terrain, sea, complex-scene or
    // wake model implements ICollectionStart.
    const Content kContents[] = {{points_present,
                                  points_scenario,
                                  points_edit,
                                  points_work,
                                  kPointPaths,
                                  true,
                                  "targets",
                                  {},
                                  nullptr,
                                  nullptr},
                                 {clutter_present,
                                  clutter_scenario,
                                  clutter_edit,
                                  clutter_work,
                                  kClutterPaths,
                                  false,
                                  "clutter",
                                  kClutterModelPaths,
                                  nullptr,
                                  nullptr},
                                 {terrain_present,
                                  terrain_scenario,
                                  terrain_edit,
                                  terrain_work,
                                  kTerrainPaths,
                                  false,
                                  "terrain",
                                  kTerrainModelPaths,
                                  "the terrain models cannot restart for a next collection",
                                  terrain_message_field},
                                 {sea_present,
                                  sea_scenario,
                                  sea_edit,
                                  sea_work,
                                  kSeaPaths,
                                  false,
                                  "sea",
                                  kSeaModelPaths,
                                  "the ocean surface and sea clutter cannot restart for a next "
                                  "collection",
                                  sea_message_field},
                                 {meshes_present,
                                  meshes_scenario,
                                  meshes_edit,
                                  meshes_work,
                                  {},
                                  false,
                                  "meshes",
                                  {},
                                  // Scatterer tables alone restart (content_rearm_blocker).
                                  "the complex-scene models of a mesh other than a scatterer "
                                  "table cannot restart for a next collection",
                                  nullptr},
                                 {wakes_present,
                                  wakes_scenario,
                                  wakes_edit,
                                  wakes_work,
                                  kWakePaths,
                                  false,
                                  "wakes",
                                  kWakeModelPaths,
                                  "the vessel wakes cannot restart for a next collection",
                                  wakes_message_field}};

    // ---------------------------------------------------------------------------------------
    // Execution: the scenario's execution keys, then the execution section of a Session.

    // The scenario's `execution` section: the run key and the budgets. The memory plan
    // chooses the blocks (FMCW and history pulses: the scenario's blocks are already those of
    // the plan).
    ParamTree scenario_execution(const ConfigData& config) {
      const Advanced& advanced = config.advanced;
      ParamTree execution =
          object({{"rng", ParamTree::list({rng_word(advanced.rng[0]), rng_word(advanced.rng[1])})},
                  {"device_budget_bytes", advanced.device_memory_budget_bytes},
                  {"pinned_budget_bytes", advanced.pinned_budget_bytes},
                  {"host_budget_bytes", advanced.host_budget_bytes}});
      if (config.mode == Mode::fmcw || history_pulses(config))
        execution.set("pulses_per_block", planned_windows(config));
      // With a sea the block size is the clutter's max_block_rows, which the scenario derives.
      if (sea_scatters(config)) execution.set("pulses_per_block", sea_block(config));
      return execution;
    }

    // Work limits that admit everything every source of carriers can produce in one block
    // (each present content, and the direct path); never below the scenario defaults.
    Node work_limits(const ConfigData& config) {
      const BlockShape shape = block_shape(config);
      WorkNeed total;
      for (const Content& content : kContents)
        if (content.present(config)) add(total, content.work(config, shape));
      if (config.advanced.synthesis.direct_path)
        add(total, {shape.legs, product(shape.legs, product(8, shape.samples))});
      Node limits = Node::map();
      limits.set("max_carriers", std::max(kDefaultMaxCarriers, total.carriers));
      limits.set("max_paths", std::max(kDefaultMaxPaths, total.carriers));
      limits.set("max_bytes", std::max(kDefaultMaxBytes, total.bytes));
      return limits;
    }

    // The execution section of a Session: the builders' section without the
    // pinned block slot and memory plan, with the typed path's plan.
    Node execution_section(const ConfigData& config, const Node& built) {
      const Advanced& advanced = config.advanced;
      Node execution = without(built, {"blocks_in_flight", "memory_plan", "work_limits"});
      execution.set("work_limits", work_limits(config));
      execution.set("host_memory_budget", kHostQueueBytes);
      Node plan = Node::map();
      plan.set("pulses_per_block", planned_windows(config));
      // Terrain and the sea: blocks of at most max_block_rows pulses (the planner's default is
      // 512).
      if (config.terrain || sea_scatters(config)) plan.set("maximum_windows", block_limit(config));
      plan.set("memory_budget_bytes", advanced.device_memory_budget_bytes);
      execution.set("memory_plan", plan);
      return execution;
    }

    // ---------------------------------------------------------------------------------------
    // The whole build.

    const char* mode_key(Mode mode) {
      switch (mode) {
        case Mode::pulse_doppler:
          return "pd";
        case Mode::fmcw:
          return "fmcw";
        case Mode::sar:
          return "sar";
      }
      return "";
    }

    // The scenario-shaped tree of one dwell (scenario_tree).
    ParamTree scenario_document(const ConfigData& config,
                                const DwellIdentity& identity,
                                TargetsIn targets_in) {
      ParamTree root = object({{"curf", object({{"scenario", 1}})},
                               {"mode", mode_key(config.mode)},
                               {"domain", config.domain == SampleDomain::frequency ? "fd" : "td"},
                               {"epoch_gps_ns", identity.epoch.gps_ns}});
      motion_section(config, identity, root);
      for (const Content& content : kContents)
        if (content.present(config)) content.scenario(config, identity, root, targets_in);
      ParamTree radar = radar_section(config, identity);
      geometry_sections(config, identity, root, radar);
      root.set("radar", std::move(radar));
      mode_sections(config, root);
      root.set("output", object({{"dir", "/"}, {"incident", false}}));
      root.set("execution", scenario_execution(config));
      return root;
    }

    // Typed-path edits of the built pipeline (edit): the geometry, the mode's timeline and
    // waveform, the receive chain, each content, then the execution section.
    void edit_pipeline(const ConfigData& config,
                       const DwellIdentity& identity,
                       scenario_detail::Pipeline& pipeline,
                       TargetsIn targets_in) {
      edit_platform(config, identity, pipeline);
      edit_timeline(config, identity, pipeline);
      edit_waveform(config, pipeline);
      for (const Content& content : kContents)
        if (content.present(config)) content.edit(config, identity, pipeline, targets_in);
      pipeline.execution = execution_section(config, pipeline.execution);
    }

    // The bistatic sections: each role's platform by its index in SimulatorConfig::platforms,
    // and the roles themselves.
    const PathMapping kRolePaths[] = {{"$.radar.transmitter", "platforms"},
                                      {"$.radar.receivers", "platforms"},
                                      {"$.platforms", "platforms"}};
    constexpr const char* kPlatformPaths[] = {"platforms[0]", "platforms[1]"};

    const PathMapping kCommonPaths[] = {{"$.mode", "mode"},
                                        {"$.domain", "domain"},
                                        {"$.platform", "platforms[0]"},
                                        {"$.execution", "advanced"},
                                        {"$.epoch_gps_ns", "epoch"}};

    // The typed part that sets a scenario key, followed by the scenario's key path below it
    // ("$.radar.prf_hz" -> "timing.prf_hz", "$.radar.waveform.duration" ->
    // "waveform.duration"); "scenario <path>" for a key no single typed part sets. The mode's
    // radar keys, the radar keys of every mode, each present content's keys and the
    // remaining sections are searched in that order.
    // A decimal index at the start of `text`, and the rest after it; false without digits.
    bool leading_index(std::string_view text, std::size_t& index, std::string_view& rest) {
      std::size_t digits = 0;
      index = 0;
      while (digits < text.size() && digits < 18 && text[digits] >= '0' && text[digits] <= '9')
        index = index * 10 + static_cast<std::size_t>(text[digits++] - '0');
      rest = text.substr(digits);
      return digits > 0 &&
             (rest.empty() || rest.front() == '.' || rest.front() == '[' || rest.front() == ']');
    }

    // The typed part of a key the motion models and the scene's two forms write: a motion
    // model's entry ("$.kinematics.m<i>" -> "motions[i]"), a trajectory target's sampled body
    // ("$.kinematics.k<j>" -> "targets.targets[j]"), a target of the plain scene by its place
    // in the list (the trajectory targets first, then "targets.plain[i]"), and a platform's
    // motion ("$.platform.kinematics" -> "platforms[i].motion"). Empty when none applies.
    std::string motion_path(std::string_view path, const ConfigData& config) {
      std::size_t index = 0;
      std::string_view rest;
      constexpr std::string_view kMotion = "$.kinematics.m", kKnot = "$.kinematics.k",
                                 kTargets = "$.scene.targets[";
      if (path.starts_with(kMotion) && leading_index(path.substr(kMotion.size()), index, rest) &&
          index < config.motions.size())
        return "motions[" + std::to_string(index) + "]" + std::string(rest);
      if (path.starts_with(kKnot) && leading_index(path.substr(kKnot.size()), index, rest) &&
          index < config.targets.targets.size())
        return "targets.targets[" + std::to_string(index) + "]" + std::string(rest);
      if (plain_scene(config) && path.starts_with(kTargets) &&
          leading_index(path.substr(kTargets.size()), index, rest) && rest.starts_with("]")) {
        const std::size_t knots = config.targets.targets.size();
        return index < knots ? "targets.targets[" + std::to_string(index) + std::string(rest)
                             : "targets.plain[" + std::to_string(index - knots) + std::string(rest);
      }
      const auto platform_motion = [&](std::string_view key, const PlatformData& platform) {
        return path.starts_with(key) && (path.size() == key.size() || path[key.size()] == '.')
                   ? std::string(kPlatformPaths[platform.index < 2 ? platform.index : 0]) +
                         ".motion"
                   : std::string();
      };
      if (!config.receiver_platform)
        return platform_motion("$.platform.kinematics", config.platform);
      std::string result = platform_motion("$.platforms.transmitter.kinematics", config.platform);
      if (result.empty())
        result = platform_motion("$.platforms.receiver.kinematics", *config.receiver_platform);
      return result;
    }

    std::string typed_path(const std::string& path, const ConfigData& config) {
      std::string result = mesh_scenario_path(path, config);
      if (!result.empty()) return result;
      result = motion_path(path, config);
      if (!result.empty()) return result;
      const auto search = [&](std::span<const PathMapping> parts) {
        for (const auto& [scenario, typed] : parts) {
          if (!result.empty() || !path.starts_with(scenario)) continue;
          const std::string rest = path.substr(scenario.size());
          if (rest.empty() || rest.front() == '.' || rest.front() == '[')
            result = std::string(typed) + rest;
        }
      };
      if (frequency_domain(config)) search(kFrequencyPaths);
      search(mode_paths(config.mode));
      if (config.receiver_platform) {
        const auto index = [](std::size_t i) { return kPlatformPaths[i < 2 ? i : 0]; };
        const PathMapping platforms[] = {
            {"$.platforms.transmitter", index(config.platform.index)},
            {"$.platforms.receiver", index(config.receiver_platform->index)}};
        search(platforms);
        search(kRolePaths);
      }
      if (!config.antenna.tx_offsets_body_m.empty()) search(kTransmitPaths);
      search(kRadarPaths);
      for (const Content& content : kContents)
        if (content.present(config)) search(content.paths);
      search(kCommonPaths);
      return result.empty() ? "scenario " + path : result;
    }

    // How the plausibility checks read the scenario of `config` (setup() only). Placeholders
    // are left out: the trajectory form's targets (listed at the origin; a target-free scene's
    // one placeholder too), a platform on knots (its scenario platform stands in for the
    // sampled model) and one on a linear motion model pinned to another reference (its
    // scenario position is at that reference, not at the dwell's epoch). Staggered or explicit
    // pulse times give the shortest interval and the first and last transmission; they, and jitter,
    // rule out history pulses. Keys are named by their typed fields; a static platform's velocity
    // is its (empty) trajectory.
    scenario_detail::PlausibilityOptions plausibility_options(const ConfigData& config,
                                                              const DwellIdentity& identity) {
      scenario_detail::PlausibilityOptions options;
      options.targets = plain_scene(config);
      const auto known = [&](const PlatformData& platform) {
        if (!platform.trajectory.times_s.empty()) return false;
        if (!platform.motion) return true;
        const MotionData& motion = config.motions[*platform.motion];
        return motion.value.kind != MotionKind::linear ||
               motion_reference(motion, identity).gps_ns == identity.epoch.gps_ns;
      };
      options.platforms =
          known(config.platform) && (!config.receiver_platform || known(*config.receiver_platform));
      const TimingData& timing = config.timing;
      const std::size_t pulses =
          static_cast<std::size_t>(std::max<std::int64_t>(timing.value.pulses, 1));
      if (!timing.pulse_times_s.empty()) {
        const std::vector<double>& times = timing.pulse_times_s;
        double shortest = std::numeric_limits<double>::infinity();
        for (std::size_t k = 1; k < times.size(); ++k)
          shortest = std::min(shortest, times[k] - times[k - 1]);
        options.shortest_pri_s = shortest;
        options.pri_name = "the shortest interval of timing.pulse_times_s";
        options.transmit_times_s = std::array<double, 2>{times.front(), times.back()};
      } else if (!timing.pri_pattern_s.empty()) {
        const std::vector<double>& pattern = timing.pri_pattern_s;
        options.shortest_pri_s = *std::min_element(pattern.begin(), pattern.end());
        options.pri_name = "the shortest interval of timing.pri_pattern_s";
        double last = 0;
        for (std::size_t k = 0; k + 1 < pulses; ++k) last += pattern[k % pattern.size()];
        options.transmit_times_s = std::array<double, 2>{0.0, last};
      }
      options.history = !options.shortest_pri_s && timing.value.jitter_bound_s == 0;
      options.locate = [&config](const std::string& path) {
        if (path == "$.platform.velocity_m_s")
          return config.platform.motion
                     ? "motions[" + std::to_string(*config.platform.motion) + "].velocity_m_s"
                     : std::string(
                           kPlatformPaths[config.platform.index < 2 ? config.platform.index : 0]) +
                           ".trajectory";
        return typed_path(path, config);
      };
      options.name = options.locate;
      return options;
    }
  }  // namespace

  ParamTree scenario_tree(const ConfigData& config,
                          const DwellIdentity& identity,
                          TargetsIn targets_in) {
    return scenario_document(config, identity, targets_in);
  }

  void edit(const ConfigData& config,
            const DwellIdentity& identity,
            scenario_detail::Pipeline& pipeline,
            TargetsIn targets_in) {
    edit_pipeline(config, identity, pipeline, targets_in);
  }

  ParamTree convert(const Node& node, std::size_t& count) { return to_tree(node, count); }

  bool targets_as_arrays(const ConfigData& config) noexcept {
    return !config.targets.targets.empty() && !plain_scene(config);
  }

  Status build_pipeline(const ConfigData& config,
                        const DwellIdentity& identity,
                        PipelineBuild& out,
                        config::Error& error,
                        TargetsIn targets_in,
                        bool setup) noexcept {
    error = {};
    try {
      const ParamTree tree = scenario_document(config, identity, targets_in);
      const scenario::RunIdentity run{kRunId, kScenarioId, kSceneVersion};
      const scenario_detail::Scenario scenario = scenario_detail::parse_scenario(tree.view(), run);
      if (setup)
        scenario_detail::check_plausibility(scenario, plausibility_options(config, identity));
      scenario_detail::Pipeline pipeline;
      scenario_detail::add_scene(scenario, pipeline);
      scenario_detail::add_platform(scenario, pipeline);
      scenario_detail::add_radar(scenario, pipeline);
      scenario_detail::add_simulation(scenario, pipeline);
      scenario_detail::add_execution(scenario, {}, pipeline);
      edit_pipeline(config, identity, pipeline, targets_in);
      PipelineBuild result;
      result.pipeline = to_tree(pipeline.document(), result.nodes);
      result.models = pipeline.models.entries().size();
      out = std::move(result);
      return success();
    } catch (const scenario_detail::ScenarioError& refusal) {
      std::snprintf(error.path, sizeof(error.path), "%s", typed_path(refusal.path, config).c_str());
      std::snprintf(error.message, sizeof(error.message), "%s", refusal.what());
      return invalid("the scenario builder refused the configuration");
    } catch (const std::bad_alloc&) {
      std::snprintf(error.message, sizeof(error.message), "%s", "out of memory");
      return failure(StatusCode::out_of_memory, "the Simulator is out of memory");
    } catch (const std::exception& unexpected) {
      std::snprintf(error.message, sizeof(error.message), "%s", unexpected.what());
      return failure(StatusCode::internal, "the pipeline build failed");
    } catch (...) {
      std::snprintf(error.message, sizeof(error.message), "%s", "unexpected failure");
      return failure(StatusCode::internal, "the pipeline build failed");
    }
  }

  std::optional<std::string> typed_pipeline_path(std::string_view path,
                                                 const ConfigData& config,
                                                 std::string_view message) {
    // A motion model's params, by its body model kinematics_m<i>.
    constexpr std::string_view kBody = "$.models.kinematics_m";
    std::size_t index = 0;
    std::string_view rest;
    if (path.starts_with(kBody) && leading_index(path.substr(kBody.size()), index, rest) &&
        index < config.motions.size() &&
        (rest.starts_with(".params") ||
         (rest.empty() && config.motions[index].value.kind == MotionKind::seakeeping))) {
      const std::string model = "motions[" + std::to_string(index) + "]";
      const std::string tail(rest.empty() ? std::string_view() : rest.substr(7));
      if (config.motions[index].value.kind != MotionKind::seakeeping) return model + tail;
      // A seakeeping model's keys are the typed Seakeeping's; its message names the field.
      const std::string named = seakeeping_field(message);
      return model + ".seakeeping" + (named.empty() ? tail : named);
    }
    // The platform model of a platform that moves by a seakeeping model is that model.
    constexpr std::string_view kPlatformParams = "$.models.platform.params";
    if (path.starts_with(kPlatformParams) && !config.receiver_platform && config.platform.motion &&
        config.motions[*config.platform.motion].value.kind == MotionKind::seakeeping) {
      const std::string named = seakeeping_field(message);
      return "motions[" + std::to_string(*config.platform.motion) + "].seakeeping" +
             (named.empty() ? std::string(path.substr(kPlatformParams.size())) : named);
    }
    if (std::string mesh = mesh_pipeline_path(path, config, message); !mesh.empty()) return mesh;
    for (const Content& content : kContents) {
      if (!content.present(config)) continue;
      for (const auto& [pipeline, typed] : content.model_paths) {
        if (!path.starts_with(pipeline)) continue;
        const std::string_view rest = path.substr(pipeline.size());
        if (!rest.empty() && rest.front() != '.' && rest.front() != '[') continue;
        // The rest of a path below a model's params is the typed part's key path (the typed
        // names are the model's keys); below the model itself (its slots) it names nothing typed.
        const bool params = pipeline.ends_with(".params");
        std::string result = std::string(typed) + (params ? std::string(rest) : std::string());
        if (content.field != nullptr) {
          // The model names its field in the message; otherwise the typed part itself.
          const std::string named = content.field(message);
          if (!named.empty()) result = named;
        }
        // The sea's epoch_gps_ns is the typed OceanSurface::epoch.
        constexpr std::string_view kSeaEpoch = "sea.surface.epoch_gps_ns";
        if (result.starts_with(kSeaEpoch))
          result = "sea.surface.epoch" + result.substr(kSeaEpoch.size());
        // The wake's frozen_epoch_gps_ns is the typed Wakes::frozen_epoch, and a vessel's
        // mesh_id is set by its mesh.
        constexpr std::string_view kFrozenEpoch = "wakes.frozen_epoch_gps_ns";
        if (result.starts_with(kFrozenEpoch))
          result = "wakes.frozen_epoch" + result.substr(kFrozenEpoch.size());
        if (result.starts_with("wakes.vessels[") && result.ends_with("].mesh_id"))
          result = result.substr(0, result.size() - 3);
        return result;
      }
    }
    return std::nullopt;
  }

  Quat steered(const Quat& mounting, const Beam& beam) noexcept {
    if (beam.azimuth_rad == 0 && beam.elevation_rad == 0) return mounting;
    const Quat azimuth{std::cos(beam.azimuth_rad / 2), 0, 0, std::sin(beam.azimuth_rad / 2)};
    const Quat elevation{std::cos(beam.elevation_rad / 2), 0, -std::sin(beam.elevation_rad / 2), 0};
    const Quat turn = beam.elevation_rad == 0 ? azimuth
                      : beam.azimuth_rad == 0 ? elevation
                                              : multiply(azimuth, elevation);
    const bool unmounted =
        mounting[0] == 1 && mounting[1] == 0 && mounting[2] == 0 && mounting[3] == 0;
    return unmounted ? turn : multiply(turn, mounting);
  }

  bool tilted(const Quat& mounting) noexcept {
    // As the antenna model reads pattern_to_body: scaled by the inverse of its norm, then
    // mounted when not the identity, and tilted when mounted with x or y nonzero.
    double norm = 0;
    for (const double value : mounting) norm += value * value;
    const double inverse_norm = 1 / std::sqrt(norm);
    Quat unit{};
    for (std::size_t i = 0; i < 4; ++i) unit[i] = mounting[i] * inverse_norm;
    const bool mounted = unit[0] != 1 || unit[1] != 0 || unit[2] != 0 || unit[3] != 0;
    return mounted && (unit[1] != 0 || unit[2] != 0);
  }

  bool points_bound(const ConfigData& config) noexcept {
    const bool meshes =
        std::any_of(config.meshes.begin(), config.meshes.end(), [](const MeshData& m) {
          return m.value.scattering.method != MeshMethod::none;
        });
    return !(config.terrain || sea_scatters(config) || meshes) || !config.targets.targets.empty() ||
           !config.targets.plain.empty();
  }

  std::int64_t block_limit(const ConfigData& config) noexcept {
    constexpr std::int64_t kLargestBlock = kMaximumBlockWindows;
    if (sea_scatters(config)) return sea_block(config);
    return config.terrain ? std::min(kLargestBlock, config.terrain->value.clutter.max_block_rows)
                          : kLargestBlock;
  }

  const char* content_rearm_blocker(const ConfigData& config) noexcept {
    for (const Content& content : kContents)
      if (content.rearm_blocker != nullptr && content.present(config) &&
          (content.present != meshes_present || meshes_block_rearm(config)))
        return content.rearm_blocker;
    return nullptr;
  }

  const char* refused_in_bistatic(std::span<const ContentRule> rules) noexcept {
    for (const ContentRule& rule : rules)
      if (rule.present && !rule.bistatic) return rule.path;
    return nullptr;
  }

  const char* bistatic_content_refusal(const ConfigData& config) noexcept {
    std::array<ContentRule, std::size(kContents)> rules{};
    for (std::size_t i = 0; i < rules.size(); ++i)
      rules[i] = {kContents[i].present(config), kContents[i].bistatic, kContents[i].path};
    return refused_in_bistatic(rules);
  }

  ParamTree run_context_tree(Epoch origin) {
    return object(
        {{"curf_run_context", object({{"schema", 1}})},
         {"run_id", static_cast<std::int64_t>(kRunId)},
         {"device", 0},
         {"scenario_id", static_cast<std::int64_t>(kScenarioId)},
         {"scene_version", static_cast<std::int64_t>(kSceneVersion)},
         {"frame",
          object({{"crs", ""},
                  {"reference_anchor", ParamTree::list({0.0, 0.0, 0.0})},
                  {"recenter_origin", ParamTree::list({0.0, 0.0, 0.0})}})},
         {"clocks", ParamTree::list({object({{"id", 1}, {"origin_gps_ns", origin.gps_ns}})})},
         {"phases",
          ParamTree::list({object({{"id", 1},
                                   {"clock_id", 1},
                                   {"origin_gps_ns", origin.gps_ns},
                                   {"phase_cycles", 0.0}})})}});
  }
}  // namespace curf::simulator_detail
