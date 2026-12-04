// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf::Simulator::update_antenna: the patterns, a table's grid, the receive array
 * and nominal_rx_jones replaced between dwells (always a rebuild), against Simulators set up
 * with the new antenna that reached the same dwell identity, and against
 * tests/simulator/reference_pd.yaml configured for the dwell where the antennas have a YAML
 * reference (isotropic and analytic patterns).
 *
 * Each check is one CTest (simulator.antenna.<check>), selected by its name on the command line:
 * - antenna.patterns: a chain of updates, each of one kind: the pattern type (isotropic,
 *   analytic, polarized, table, and back), the family and its shape parameters, the gain, the
 *   mounting, the polarization, nominal_rx_jones set, changed and cleared, a table of the same
 *   size with other values and of another size, and a table to an analytic pattern and back.
 *   Then chains that change each field the pipeline reads alone: an isotropic gain; a gaussian
 *   pattern's azimuth and elevation beamwidths, a sinc pattern's elevation null, a cos_n
 *   pattern's azimuth and elevation exponents; a polarized pattern's slant angle, Jones vector,
 *   beamwidth and family; a table's reference frequency, outside H and outside V values,
 *   azimuth and elevation axes (the same fields), H field alone, V field alone, mounting and
 *   gain. Each update rebuilds with its reason ("the antenna patterns changed" or "antenna.
 *   nominal_rx_jones changed"), and the dwell equals, byte for byte, that of a Simulator set up
 *   with the antenna at the same dwell identity (and the YAML reference for isotropic and
 *   analytic patterns); the next dwell, with nothing pending, is in place and equals its
 *   reference too.
 * - antenna.array: a receive array added (4 channels), its transmit offset added, 2 channels,
 *   another transmit offset, and the array removed: each rebuilt ("the receive array
 *   changed"), with the output shape [channels, pulses, samples] following it in
 *   device_output() and host_output(), each dwell (and the in-place dwell after it) equal to a
 *   Simulator set up with that array at the same dwell identity, whose noise is drawn per
 *   channel, transmission ID and sample.
 * - antenna.unchanged: values equal to the applied ones (fields the pattern type, family and
 *   polarization kind do not read changed, an isotropic mounting with a -0.0 component, a
 *   table re-sent from other storage with the same grid, which then shares the applied
 *   storage, the same receive array) are in place and give the dwell without the update.
 * - antenna.refusals: every refusal setup() gives for an antenna value, through
 *   update_antenna() with the same code and path and nothing changed; before setup(); the
 *   rules between parts refused by execute() as setup() refuses them (nominal_rx_jones with
 *   two scalar antennas, a table without it, the direct path with a polarized pattern, a
 *   table and a channel count the device budget does not hold, caller storage too small for
 *   more channels), each leaving the last dwell, its report and the pending update; then a
 *   valid update runs.
 * - antenna.interaction: an update before the first dwell; two updates before one dwell; two
 *   updates with the same new table grid before one dwell, the second sharing the pending
 *   storage of the first; an
 *   antenna together with a pulse count, a waveform, a gain, a beam, targets and platform
 *   knots in one dwell; a beam set while the patterns are isotropic, used once an update makes
 *   them analytic; in-place beam, gain, carrier, PRF and pulse-count changes after an antenna
 *   update, equal to the same dwells rebuilt; setup() discards a pending update.
 * - antenna.memory: 1024 by 1024 tables on both patterns replaced six times: each update holds
 *   new storage, the applied storage is released when the dwell with the new antenna runs
 *   (observed through weak pointers), and the process's resident memory does not grow from
 *   one replacement to the next beyond a fraction of one grid.
 */
#include <malloc.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>

#include "internal.hpp"
#include "support.hpp"

namespace {
  using namespace simtest;
  namespace detail = curf::simulator_detail;
  using Quat = std::array<double, 4>;

  constexpr std::int64_t kDwellNs = 6400000;  // 64 pulses at 10 kHz
  // A device budget that holds the base pipeline in blocks of 64 pulses, but neither two 1024
  // by 1024 tables (16 MiB each) nor 64 receive channels in those blocks.
  constexpr std::int64_t kTightBudget = std::int64_t{16} << 20;

  detail::DwellRecord record_of(const Simulator& simulator) {
    detail::DwellRecord record;
    require(detail::dwell_record(simulator, record), "dwell_record");
    return record;
  }

  void probe(Simulator& simulator, const detail::Probe& value) {
    require(detail::set_probe(simulator, value), "set_probe");
  }

  detail::TableStorage storage_of(const Simulator& simulator) {
    detail::TableStorage storage;
    require(detail::table_storage(simulator, storage), "table_storage");
    return storage;
  }

  // last_dwell() reports `route` with `reason`.
  void reported(const Simulator& simulator,
                sim::DwellRoute route,
                const std::string& reason,
                const std::string& label) {
    sim::DwellReport report;
    ok(simulator.last_dwell(report), simulator, label + ": last_dwell");
    const std::string text = report.reason ? report.reason : "";
    require(report.route == route && text == reason,
            label + ": last_dwell reports route " + std::to_string(static_cast<int>(report.route)) +
                " (\"" + text + "\"), expected " + std::to_string(static_cast<int>(route)) +
                " (\"" + reason + "\")");
  }

  void in_place(const Simulator& simulator, const std::string& label) {
    reported(simulator, sim::DwellRoute::in_place, "", label);
  }

  void rebuilt(const Simulator& simulator, const std::string& reason, const std::string& label) {
    reported(simulator, sim::DwellRoute::rebuilt, reason, label);
  }

  const std::string kPatterns = "the antenna patterns changed";
  const std::string kArray = "the receive array changed";
  const std::string kJones = "antenna.nominal_rx_jones changed";

  // The base targets on straight tracks over [-10 ms, 1 s] (more than 150 dwells), and a
  // platform moving at 5 m/s along x on the same knots.
  struct Long {
    std::vector<double> times{-0.01, 0.25, 0.5, 0.75, 1.0};
    std::vector<std::vector<std::array<double, 3>>> positions;
    std::vector<sim::TargetTrajectory> list;
    std::vector<std::array<double, 3>> platform_position;
    explicit Long(const Base& base) {
      const std::array<std::array<double, 3>, 3> velocity{
          {{30.0, -100.0, 0.0}, {-50.0, 0.0, 0.0}, {10.0, -20.0, 0.0}}};
      for (std::size_t n = 0; n < base.target_list.size(); ++n) {
        const std::array<double, 3> start = base.target_list[n].position_m.front();
        std::vector<std::array<double, 3>> rows;
        rows.reserve(times.size());
        for (const double t : times)
          rows.push_back({start[0] + velocity[n][0] * (t + 0.01),
                          start[1] + velocity[n][1] * (t + 0.01),
                          start[2] + velocity[n][2] * (t + 0.01)});
        positions.push_back(rows);
      }
      for (std::size_t n = 0; n < base.target_list.size(); ++n) {
        sim::TargetTrajectory target = base.target_list[n];
        target.position_m = positions[n];
        target.velocity_m_s = {};
        list.push_back(target);
      }
      for (const double t : times) platform_position.push_back({5.0 * t, 0.0, 0.0});
    }
    Long(const Long&) = delete;
    Long& operator=(const Long&) = delete;
    [[nodiscard]] sim::TargetUpdate update() const { return {{Epoch{kEpoch}, times}, list}; }
    [[nodiscard]] sim::PlatformTrajectory platform() const {
      return {{Epoch{kEpoch}, times}, platform_position, {}, {}};
    }
    // The reference's scene and platform for them (a static platform).
    [[nodiscard]] Overrides overrides() const {
      return {{"models.scene.params.trajectory", trajectory_yaml(update())},
              {"models.platform", static_platform_yaml()}};
    }
  };

  // A table grid of `columns` by `rows` nodes over [-0.5, 0.5] by [-0.25, 0.25] rad, its values
  // set by `variant`.
  struct Grid {
    std::vector<double> az, el;
    std::vector<std::array<double, 2>> h, v;
    Grid(std::size_t columns, std::size_t rows, double variant)
        : az(columns), el(rows), h(columns * rows), v(columns * rows) {
      for (std::size_t i = 0; i < columns; ++i)
        az[i] = -0.5 + static_cast<double>(i) / static_cast<double>(columns - 1);
      for (std::size_t j = 0; j < rows; ++j)
        el[j] = -0.25 + 0.5 * static_cast<double>(j) / static_cast<double>(rows - 1);
      for (std::size_t j = 0; j < rows; ++j)
        for (std::size_t i = 0; i < columns; ++i) {
          const double f = std::cos(variant * az[i]) * std::cos((2.0 + variant) * el[j]);
          const double phase = variant * az[i] - 4.0 * el[j];
          h[j * columns + i] = {f * std::cos(phase), f * std::sin(phase)};
          v[j * columns + i] = {0.1 * f, 0.05 * az[i]};
        }
    }
    Grid(const Grid&) = delete;
    Grid& operator=(const Grid&) = delete;
    [[nodiscard]] sim::AntennaPattern pattern(double gain = 1000.0) const {
      sim::AntennaPattern value{.type = sim::AntennaType::table, .power_gain = gain};
      value.table = {.reference_frequency_hz = 9.5e9,
                     .azimuth_rad = az,
                     .elevation_rad = el,
                     .field_h = h,
                     .field_v = v,
                     .outside_h = {0.01, 0.0},
                     .outside_v = {0.0, 0.0}};
      return value;
    }
  };

  constexpr std::array<std::array<double, 2>, 2> kH{{{1.0, 0.0}, {0.0, 0.0}}};
  constexpr std::array<std::array<double, 2>, 2> kV{{{0.0, 0.0}, {1.0, 0.0}}};
  const Quat kYaw{0.9950041652780258, 0.0, 0.0, 0.09983341664682815};

  sim::AntennaPattern isotropic(double gain = 1000.0) {
    return {.type = sim::AntennaType::isotropic, .power_gain = gain};
  }
  sim::AntennaPattern gaussian(double az = 0.6, double el = 0.8, double gain = 1000.0) {
    return {.type = sim::AntennaType::analytic,
            .family = sim::PatternFamily::gaussian,
            .az_beamwidth_rad = az,
            .el_beamwidth_rad = el,
            .power_gain = gain};
  }
  sim::AntennaPattern sinc(double az, double el, double gain = 1000.0) {
    return {.type = sim::AntennaType::analytic,
            .family = sim::PatternFamily::sinc,
            .az_null_rad = az,
            .el_null_rad = el,
            .power_gain = gain};
  }
  sim::AntennaPattern polarized(sim::Polarization polarization) {
    return {.type = sim::AntennaType::polarized,
            .family = sim::PatternFamily::gaussian,
            .az_beamwidth_rad = 0.6,
            .el_beamwidth_rad = 0.8,
            .power_gain = 1000.0,
            .polarization = polarization};
  }
  sim::AntennaPattern cos_n(double az, double el, double gain = 1000.0) {
    return {.type = sim::AntennaType::analytic,
            .family = sim::PatternFamily::cos_n,
            .az_exponent = az,
            .el_exponent = el,
            .power_gain = gain};
  }
  sim::Antenna both(const sim::AntennaPattern& pattern) { return {pattern, pattern, {}, {}}; }

  // `antenna` with `edit` applied to both patterns.
  sim::Antenna edited(sim::Antenna antenna, const std::function<void(sim::AntennaPattern&)>& edit) {
    edit(antenna.transmit);
    edit(antenna.receive);
    return antenna;
  }

  std::string quaternion_text(const Quat& q) {
    return "[" + real(q[0]) + ", " + real(q[1]) + ", " + real(q[2]) + ", " + real(q[3]) + "]";
  }

  // The reference model of an isotropic or analytic pattern (YAML flow text).
  std::string model_yaml(const sim::AntennaPattern& p) {
    if (p.type == sim::AntennaType::isotropic)
      return "{type: curf.simulation.antenna.isotropic, params: {power_gain: " +
             real(p.power_gain) + "}}";
    std::string params = p.family == sim::PatternFamily::gaussian
                             ? "family: gaussian, az_beamwidth_rad: " + real(p.az_beamwidth_rad) +
                                   ", el_beamwidth_rad: " + real(p.el_beamwidth_rad)
                             : "family: sinc, az_null_rad: " + real(p.az_null_rad) +
                                   ", el_null_rad: " + real(p.el_null_rad);
    params += ", power_gain: " + real(p.power_gain);
    if (p.pattern_to_body != Quat{1.0, 0.0, 0.0, 0.0})
      params += ", pattern_to_body: " + quaternion_text(p.pattern_to_body);
    return "{type: curf.simulation.antenna.analytic, params: {" + params + "}}";
  }

  // Whether the reference can be written for `a` (isotropic and analytic patterns without an
  // array or a receive reference).
  bool has_yaml(const sim::Antenna& a) {
    const auto simple = [](const sim::AntennaPattern& p) {
      return p.type == sim::AntennaType::isotropic ||
             (p.type == sim::AntennaType::analytic && p.family != sim::PatternFamily::cos_n);
    };
    return simple(a.transmit) && simple(a.receive) && !a.array && !a.nominal_rx_jones;
  }

  // reference_pd.yaml with the antennas `a` for dwell k of unchanged 64-pulse dwells, on the
  // long tracks.
  Dwell yaml_reference(const sim::Antenna& a, const Long& tracks, std::int64_t k) {
    Overrides edits = dwell_overrides(k, kEpoch + k * kDwellNs, 64);
    for (const auto& edit : tracks.overrides()) edits.push_back(edit);
    edits.emplace_back("models.tx_antenna", model_yaml(a.transmit));
    edits.emplace_back("models.rx_antenna", model_yaml(a.receive));
    return run_reference(edits, 64, 1, 256).front();
  }

  // The configuration of these tests: the base radar on the long tracks with a static platform.
  sim::SimulatorConfig configured(const Base& base, const sim::Antenna& antenna) {
    sim::SimulatorConfig config = base.config();
    config.platforms = {};
    config.antenna = antenna;
    return config;
  }

  // Dwells 0 to count - 1 of a Simulator set up with `config` and the long tracks, nothing
  // else changed: dwell k has collection ID 1 + k and transmission-ID offset 64 k.
  std::vector<Dwell> fresh(const sim::SimulatorConfig& config,
                           const Long& tracks,
                           std::size_t count,
                           const std::string& label) {
    Simulator simulator;
    ok(simulator.setup(config), simulator, label + ": reference setup");
    ok(simulator.update_targets(tracks.update()), simulator, label + ": reference targets");
    std::vector<Dwell> dwells;
    for (std::size_t k = 0; k < count; ++k) {
      ok(simulator.execute(), simulator, label + ": reference dwell " + std::to_string(k));
      dwells.push_back(typed_dwell(simulator));
    }
    return dwells;
  }

  // The output shape in device_output() and host_output().
  void shaped(Simulator& simulator, std::int64_t channels, const std::string& label) {
    sim::DwellOutput device, host;
    ok(simulator.device_output(device), simulator, label + ": device_output");
    ok(simulator.host_output(host), simulator, label + ": host_output");
    for (const sim::DwellOutput* output : {&device, &host})
      require(output->channels == channels && output->pulses == 64 && output->samples == 256 &&
                  output->bytes == static_cast<std::size_t>(channels * 64 * 256) * 8,
              label + ": the output shape is [" + std::to_string(output->channels) + ", " +
                  std::to_string(output->pulses) + ", " + std::to_string(output->samples) +
                  "], expected [" + std::to_string(channels) + ", 64, 256]");
    const Dwell copied = typed_dwell(simulator);
    require(std::memcmp(host.data, copied.iq.data(), host.bytes) == 0,
            label + ": host_output() differs from device_output()");
  }

  struct State {
    std::string name;
    sim::Antenna antenna;
    std::string reason;  ///< why the update to it rebuilds
  };

  // A Simulator set up with states[0], then for each later state an update_antenna() and two
  // dwells: the first rebuilt with the state's reason, the second, with nothing pending, in
  // place. Each dwell equals the same dwell of a Simulator set up with that state's antenna
  // (and the YAML reference where one can be written); the output has one channel per
  // receive-array row.
  void chain(const std::string& name, const std::vector<State>& states) {
    Base base;
    const Long tracks(base);
    Simulator simulator;
    ok(simulator.setup(configured(base, states.front().antenna)), simulator, name + ": setup");
    ok(simulator.update_targets(tracks.update()), simulator, name + ": targets");
    ok(simulator.execute(), simulator, name + ": dwell 0");
    for (std::size_t i = 1; i < states.size(); ++i) {
      const State& state = states[i];
      const std::string label = name + ", " + state.name;
      ok(simulator.update_antenna(state.antenna), simulator, label + ": update_antenna");
      const std::int64_t channels =
          state.antenna.array
              ? static_cast<std::int64_t>(state.antenna.array->rx_offsets_body_m.size())
              : 1;
      const std::vector<Dwell> reference =
          fresh(configured(base, state.antenna), tracks, 2 * i + 1, label);
      for (std::size_t k = 2 * i - 1; k <= 2 * i; ++k) {
        const std::string dwell = label + ", dwell " + std::to_string(k);
        ok(simulator.execute(), simulator, dwell);
        if (k == 2 * i - 1)
          rebuilt(simulator, state.reason, dwell);
        else
          in_place(simulator, dwell);
        shaped(simulator, channels, dwell);
        const Dwell typed = typed_dwell(simulator);
        same(typed, reference[k], dwell + " against a Simulator set up with it");
        if (has_yaml(state.antenna))
          same(typed,
               yaml_reference(state.antenna, tracks, static_cast<std::int64_t>(k)),
               dwell + " against the YAML reference");
        signal_present(typed, dwell);
      }
      std::printf("%s: rebuilt (%s), then in place; equal to a Simulator set up with it%s\n",
                  label.c_str(),
                  state.reason.c_str(),
                  has_yaml(state.antenna) ? " and to the YAML reference" : "");
    }
  }

  // Chains in which each update changes one field the pipeline reads (and nothing else) from
  // the state before it.
  void analytic_fields() {
    chain("analytic fields",
          {{"isotropic", both(isotropic()), ""},
           {"isotropic power_gain", both(isotropic(500.0)), kPatterns},
           {"analytic gaussian (type)", both(gaussian()), kPatterns},
           {"gaussian az_beamwidth_rad", both(gaussian(0.5, 0.8)), kPatterns},
           {"gaussian el_beamwidth_rad", both(gaussian(0.5, 0.7)), kPatterns},
           {"sinc (family)", both(sinc(0.4, 0.6)), kPatterns},
           {"sinc el_null_rad", both(sinc(0.4, 0.5)), kPatterns},
           {"cos_n (family)", both(cos_n(2.0, 3.0)), kPatterns},
           {"cos_n az_exponent", both(cos_n(1.5, 3.0)), kPatterns},
           {"cos_n el_exponent", both(cos_n(1.5, 2.5)), kPatterns}});
  }

  void polarization_fields() {
    const sim::Antenna h = both(polarized({.kind = sim::PolarizationKind::h}));
    const sim::Antenna slant =
        both(polarized({.kind = sim::PolarizationKind::slant, .angle_rad = 0.3}));
    const sim::Antenna turned =
        edited(slant, [](sim::AntennaPattern& p) { p.polarization.angle_rad = 0.5; });
    const sim::Antenna jones = both(polarized(
        {.kind = sim::PolarizationKind::explicit_jones, .jones = {{{0.6, 0.0}, {0.0, 0.8}}}}));
    const sim::Antenna other_jones = edited(jones, [](sim::AntennaPattern& p) {
      p.polarization.jones = {{{0.8, 0.0}, {0.0, 0.6}}};
    });
    const sim::Antenna narrower =
        edited(other_jones, [](sim::AntennaPattern& p) { p.az_beamwidth_rad = 0.5; });
    const sim::Antenna sinc_family = edited(narrower, [](sim::AntennaPattern& p) {
      p.family = sim::PatternFamily::sinc;
      p.az_null_rad = 0.4;
      p.el_null_rad = 0.6;
    });
    const sim::Antenna isotropic_family = edited(sinc_family, [](sim::AntennaPattern& p) {
      p.family = sim::PatternFamily::isotropic;
    });
    chain("polarization fields",
          {{"polarized H", h, ""},
           {"slant (kind)", slant, kPatterns},
           {"slant angle_rad", turned, kPatterns},
           {"explicit_jones (kind)", jones, kPatterns},
           {"explicit_jones jones", other_jones, kPatterns},
           {"polarized az_beamwidth_rad", narrower, kPatterns},
           {"polarized sinc (family)", sinc_family, kPatterns},
           {"polarized isotropic (family)", isotropic_family, kPatterns}});
  }

  void table_fields() {
    const Grid small(3, 2, 2.0);
    static const std::vector<double> kAzimuth{-0.45, 0.0, 0.5}, kElevation{-0.2, 0.25};
    std::vector<std::array<double, 2>> h = small.h, v = small.v;
    h[1] = {h[1][0] + 0.25, h[1][1] - 0.125};
    v[4] = {v[4][0] - 0.0625, v[4][1] + 0.25};
    sim::Antenna table = both(small.pattern());
    table.nominal_rx_jones = kH;
    const sim::Antenna frequency =
        edited(table, [](sim::AntennaPattern& p) { p.table.reference_frequency_hz = 9.0e9; });
    const sim::Antenna outside_h =
        edited(frequency, [](sim::AntennaPattern& p) { p.table.outside_h = {0.02, 0.01}; });
    const sim::Antenna outside_v =
        edited(outside_h, [](sim::AntennaPattern& p) { p.table.outside_v = {0.005, -0.002}; });
    const sim::Antenna azimuth =
        edited(outside_v, [](sim::AntennaPattern& p) { p.table.azimuth_rad = kAzimuth; });
    const sim::Antenna elevation =
        edited(azimuth, [](sim::AntennaPattern& p) { p.table.elevation_rad = kElevation; });
    const sim::Antenna field_h =
        edited(elevation, [&](sim::AntennaPattern& p) { p.table.field_h = h; });
    const sim::Antenna field_v =
        edited(field_h, [&](sim::AntennaPattern& p) { p.table.field_v = v; });
    sim::Antenna mounted = field_v;
    mounted.transmit.pattern_to_body = kYaw;
    const sim::Antenna gained =
        edited(mounted, [](sim::AntennaPattern& p) { p.power_gain = 500.0; });
    chain("table fields",
          {{"a 3 by 2 table", table, ""},
           {"reference_frequency_hz", frequency, kPatterns},
           {"outside_h", outside_h, kPatterns},
           {"outside_v", outside_v, kPatterns},
           {"azimuth_rad (the same fields)", azimuth, kPatterns},
           {"elevation_rad (the same fields)", elevation, kPatterns},
           {"field_h (field_v equal)", field_h, kPatterns},
           {"field_v (field_h equal)", field_v, kPatterns},
           {"a yaw mounting of the transmit table", mounted, kPatterns},
           {"power_gain", gained, kPatterns}});
  }

  void patterns() {
    const Grid small(3, 2, 2.0), other(3, 2, 1.5), large(40, 30, 3.0);
    sim::Antenna yawed = both(sinc(0.4, 0.6, 500.0));
    yawed.transmit.pattern_to_body = kYaw;
    sim::Antenna linear{polarized({.kind = sim::PolarizationKind::h}),
                        polarized({.kind = sim::PolarizationKind::slant, .angle_rad = 0.3}),
                        {},
                        {}};
    sim::Antenna with_v = linear, with_h = linear;
    with_v.nominal_rx_jones = kV;
    with_h.nominal_rx_jones = kH;
    sim::Antenna table = both(small.pattern()), other_values = both(other.pattern()),
                 other_size = both(large.pattern());
    table.nominal_rx_jones = other_values.nominal_rx_jones = other_size.nominal_rx_jones = kH;
    chain("patterns",
          {{"isotropic", both(isotropic()), ""},
           {"analytic gaussian (type)", both(gaussian()), kPatterns},
           {"analytic sinc (family)", both(sinc(0.5, 0.6)), kPatterns},
           {"analytic sinc of another null (shape)", both(sinc(0.4, 0.6)), kPatterns},
           {"analytic sinc of another gain (gain)", both(sinc(0.4, 0.6, 500.0)), kPatterns},
           {"a yaw mounting (mounting)", yawed, kPatterns},
           {"polarized H and slant (type)", linear, kPatterns},
           {"polarized V and slant (polarization)",
            {polarized({.kind = sim::PolarizationKind::v}), linear.receive, {}, {}},
            kPatterns},
           {"polarized H and slant (back)", linear, kPatterns},
           {"nominal_rx_jones V (set)", with_v, kJones},
           {"nominal_rx_jones H (changed)", with_h, kJones},
           {"nominal_rx_jones absent (cleared)", linear, kJones},
           {"a 3 by 2 table (type)", table, kPatterns},
           {"a 3 by 2 table of other values", other_values, kPatterns},
           {"a 40 by 30 table (size)", other_size, kPatterns},
           {"analytic gaussian (from a table)", both(gaussian(0.5, 0.7)), kPatterns},
           {"the 40 by 30 table again", other_size, kPatterns},
           {"isotropic (back)", both(isotropic()), kPatterns}});
    analytic_fields();
    polarization_fields();
    table_fields();
  }

  void array() {
    static const std::vector<std::array<double, 3>> kFour{{0.0, -0.0225, 0.0},
                                                          {0.0, -0.0075, 0.0},
                                                          {0.0, 0.0075, 0.0},
                                                          {0.0, 0.0225, 0.0}};
    static const std::vector<std::array<double, 3>> kTwo{{0.0, -0.01, 0.0}, {0.0, 0.01, 0.0}};
    const auto with = [](std::optional<sim::ReceiveArray> array) {
      sim::Antenna antenna = both(gaussian());
      antenna.array = array;
      return antenna;
    };
    chain("array",
          {{"no array", with(std::nullopt), ""},
           {"four elements", with(sim::ReceiveArray{kFour, std::nullopt}), kArray},
           {"a transmit offset",
            with(sim::ReceiveArray{kFour, std::array<double, 3>{0.1, 0.0, 0.0}}),
            kArray},
           {"two elements",
            with(sim::ReceiveArray{kTwo, std::array<double, 3>{0.1, 0.0, 0.0}}),
            kArray},
           {"another transmit offset",
            with(sim::ReceiveArray{kTwo, std::array<double, 3>{0.0, 0.05, 0.0}}),
            kArray},
           {"no array again", with(std::nullopt), kArray}});
  }

  // Updates whose values equal the applied ones in every field the pipeline reads: in place,
  // and the dwells of a Simulator without the updates.
  void unchanged() {
    Base base;
    const Long tracks(base);
    const Grid grid(40, 30, 3.0), unread(3, 2, 2.0);
    const Grid copy(40, 30, 3.0);  // the same values in other storage
    // Every field a pattern type does not read set to another value.
    const auto noise = [&](sim::AntennaPattern p) {
      if (p.type != sim::AntennaType::polarized)
        p.polarization = {.kind = sim::PolarizationKind::explicit_jones,
                          .angle_rad = 0.7,
                          .jones = {{{0.6, 0.0}, {0.0, 0.8}}}};
      if (p.type != sim::AntennaType::table) p.table = unread.pattern().table;
      if (p.type == sim::AntennaType::table || p.type == sim::AntennaType::isotropic)
        p.family = sim::PatternFamily::cos_n;
      if (p.family != sim::PatternFamily::gaussian || p.type == sim::AntennaType::table ||
          p.type == sim::AntennaType::isotropic) {
        p.az_beamwidth_rad = 0.11;
        p.el_beamwidth_rad = 0.12;
      }
      if (p.family != sim::PatternFamily::sinc) {
        p.az_null_rad = 0.21;
        p.el_null_rad = 0.22;
      }
      if (p.family != sim::PatternFamily::cos_n || p.type == sim::AntennaType::table ||
          p.type == sim::AntennaType::isotropic) {
        p.az_exponent = 1.5;
        p.el_exponent = 2.5;
      }
      return p;
    };
    sim::AntennaPattern h = polarized({.kind = sim::PolarizationKind::h});
    sim::AntennaPattern h_noise = noise(h);
    h_noise.polarization = {.kind = sim::PolarizationKind::h,
                            .angle_rad = 0.4,
                            .jones = {{{0.0, 1.0}, {1.0, 0.0}}}};
    sim::AntennaPattern iso_family = polarized({.kind = sim::PolarizationKind::lhc});
    iso_family.family = sim::PatternFamily::isotropic;
    sim::AntennaPattern iso_family_noise = iso_family;
    iso_family_noise.az_beamwidth_rad = 0.3;
    iso_family_noise.az_exponent = 4.0;
    iso_family_noise.polarization.angle_rad = 0.9;
    sim::AntennaPattern signed_zero = isotropic();
    signed_zero.pattern_to_body = {1.0, -0.0, 0.0, -0.0};
    sim::Antenna table = both(grid.pattern()), table_copy = both(copy.pattern()),
                 table_noise = both(noise(copy.pattern()));
    table.nominal_rx_jones = table_copy.nominal_rx_jones = table_noise.nominal_rx_jones = kH;
    static const std::vector<std::array<double, 3>> kRows{{0.0, -0.01, 0.0}, {0.0, 0.01, 0.0}};
    static const std::vector<std::array<double, 3>> kRowsCopy = kRows;
    sim::Antenna array = both(gaussian()), array_copy = both(noise(gaussian()));
    array.array = sim::ReceiveArray{kRows, std::array<double, 3>{0.1, 0.0, 0.0}};
    array_copy.array = sim::ReceiveArray{kRowsCopy, std::array<double, 3>{0.1, 0.0, 0.0}};
    struct Case {
      std::string name;
      sim::Antenna applied;
      std::vector<sim::Antenna> equal;
    };
    const std::vector<Case> cases{
        {"isotropic", both(isotropic()), {both(noise(isotropic())), both(signed_zero)}},
        {"analytic gaussian", both(gaussian()), {both(noise(gaussian())), both(gaussian())}},
        {"analytic sinc with a mounting",
         [&] {
           sim::Antenna a = both(sinc(0.4, 0.6));
           a.receive.pattern_to_body = kYaw;
           return a;
         }(),
         {[&] {
           sim::Antenna a = both(noise(sinc(0.4, 0.6)));
           a.receive.pattern_to_body = kYaw;
           return a;
         }()}},
        {"polarized H and an isotropic LHC",
         {h, iso_family, {}, {}},
         {{h_noise, iso_family_noise, {}, {}}}},
        {"a 40 by 30 table", table, {table_copy, table_noise, table}},
        {"a receive array", array, {array_copy}}};
    for (const Case& c : cases) {
      const sim::SimulatorConfig config = configured(base, c.applied);
      const std::vector<Dwell> reference = fresh(config, tracks, c.equal.size() + 1, c.name);
      Simulator simulator;
      ok(simulator.setup(config), simulator, c.name + ": setup");
      ok(simulator.update_targets(tracks.update()), simulator, c.name + ": targets");
      ok(simulator.execute(), simulator, c.name + ": dwell 0");
      const detail::TableStorage applied = storage_of(simulator);
      for (std::size_t j = 0; j < c.equal.size(); ++j) {
        const std::string label = c.name + ", equal value " + std::to_string(j);
        ok(simulator.update_antenna(c.equal[j]), simulator, label + ": update_antenna");
        const detail::TableStorage pending = storage_of(simulator);
        require(pending.has_pending, label + ": no update is pending");
        // A table grid equal to the applied one shares its storage.
        for (std::size_t f = 0; f < 4; ++f)
          require(pending.pending[f].lock() == applied.applied[f].lock(),
                  label + ": an equal table grid does not share the applied storage");
        ok(simulator.execute(), simulator, label);
        in_place(simulator, label);
        same(typed_dwell(simulator), reference[j + 1], label + " against no update");
      }
      std::printf("%s: %zu equal antennas in place, equal to no update\n",
                  c.name.c_str(),
                  c.equal.size());
    }
    // Before the first dwell an equal antenna is a restage of the pipeline setup() built.
    const sim::SimulatorConfig config = configured(base, both(gaussian()));
    Simulator first;
    ok(first.setup(config), first, "first: setup");
    ok(first.update_antenna(both(noise(gaussian()))), first, "first: update_antenna");
    ok(first.update_targets(tracks.update()), first, "first: targets");
    ok(first.execute(), first, "first: dwell 0");
    in_place(first, "an equal antenna before the first dwell");
    same(typed_dwell(first), fresh(config, tracks, 1, "first").front(), "first: dwell 0");
  }

  // The code and path of `status` and `simulator.last_error()`.
  std::string refusal_text(const Status& status, const Simulator& simulator) {
    return std::to_string(static_cast<int>(status.code)) + " at " + simulator.last_error().path;
  }

  // A refused execute() changed nothing: the last dwell's bytes, its report and the pending
  // update are as they were.
  void kept(Simulator& simulator,
            const Dwell& last,
            sim::DwellRoute route,
            const std::string& reason,
            const std::string& label) {
    same(typed_dwell(simulator), last, label + ": the last dwell after the refusal");
    reported(simulator, route, reason, label + ": the report after the refusal");
    require(storage_of(simulator).has_pending, label + ": the update is no longer pending");
  }

  void refusals() {
    Base base;
    const Long tracks(base);
    const Grid grid(3, 2, 2.0);
    // Before setup().
    {
      Simulator empty;
      const Status status = empty.update_antenna(both(gaussian()));
      require(status.code == StatusCode::invalid_argument,
              "update_antenna before setup() was not refused with invalid_argument");
    }
    // Every antenna value setup() refuses.
    std::vector<std::pair<std::string, sim::Antenna>> bad;
    const auto add = [&](const std::string& name, const std::function<void(sim::Antenna&)>& edit) {
      sim::Antenna antenna = both(gaussian());
      edit(antenna);
      bad.emplace_back(name, antenna);
    };
    static const std::vector<double> kOne{0.0}, kFlat{0.0, 0.0}, kWide{-4.0, 0.0},
        kAxis{-0.5, 0.0, 1.7};
    static const std::vector<std::array<double, 2>> kShort(5, {1.0, 0.0});
    static const std::vector<std::array<double, 2>> kLarge{{1.0, 0.0},
                                                           {2.0e6, 0.0},
                                                           {1.0, 0.0},
                                                           {1.0, 0.0},
                                                           {1.0, 0.0},
                                                           {1.0, 0.0}};
    static const std::vector<std::array<double, 3>> kNone;
    static const std::vector<std::array<double, 3>> kSixtyFive(65, {0.0, 0.0, 0.0});
    static const std::vector<std::array<double, 3>> kNan{{0.0, 0.0, 0.0}, {0.0, std::nan(""), 0.0}};
    static const std::vector<std::array<double, 3>> kOneRow{{0.0, 0.0, 0.0}};
    const sim::AntennaPattern table = grid.pattern();
    add("a negative gain", [](sim::Antenna& a) { a.transmit.power_gain = -1.0; });
    add("an isotropic mounting", [](sim::Antenna& a) {
      a.transmit = isotropic();
      a.transmit.pattern_to_body = kYaw;
    });
    add("a zero beamwidth", [](sim::Antenna& a) { a.receive.az_beamwidth_rad = 0.0; });
    add("a zero sinc null", [](sim::Antenna& a) { a.receive = sinc(0.0, 0.5); });
    add("a negative exponent", [](sim::Antenna& a) {
      a.receive.family = sim::PatternFamily::cos_n;
      a.receive.el_exponent = -1.0;
    });
    add("an isotropic analytic family",
        [](sim::Antenna& a) { a.transmit.family = sim::PatternFamily::isotropic; });
    add("an unknown family",
        // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange): the value refused
        [](sim::Antenna& a) { a.transmit.family = static_cast<sim::PatternFamily>(9); });
    add("an unknown type",
        // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange): the value refused
        [](sim::Antenna& a) { a.receive.type = static_cast<sim::AntennaType>(9); });
    add("a zero mounting",
        [](sim::Antenna& a) { a.receive.pattern_to_body = {0.0, 0.0, 0.0, 0.0}; });
    add("a slant angle that is not finite", [](sim::Antenna& a) {
      a.receive = polarized({.kind = sim::PolarizationKind::slant, .angle_rad = INFINITY});
    });
    add("a zero Jones vector", [](sim::Antenna& a) {
      a.receive = polarized(
          {.kind = sim::PolarizationKind::explicit_jones, .jones = {{{0.0, 0.0}, {0.0, 0.0}}}});
    });
    add("an unknown polarization", [](sim::Antenna& a) {
      // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange): the value refused
      a.transmit = polarized({.kind = static_cast<sim::PolarizationKind>(9)});
    });
    add("a table frequency of 0", [&](sim::Antenna& a) {
      a.transmit = table;
      a.transmit.table.reference_frequency_hz = 0.0;
      a.nominal_rx_jones = kH;
    });
    add("a table gain above 1e12", [&](sim::Antenna& a) {
      a.receive = table;
      a.receive.power_gain = 2.0e12;
      a.nominal_rx_jones = kH;
    });
    add("one azimuth node", [&](sim::Antenna& a) {
      a.transmit = table;
      a.transmit.table.azimuth_rad = kOne;
    });
    add("an azimuth that does not increase", [&](sim::Antenna& a) {
      a.transmit = table;
      a.transmit.table.azimuth_rad = kFlat;
    });
    add("an azimuth below -pi", [&](sim::Antenna& a) {
      a.transmit = table;
      a.transmit.table.azimuth_rad = kWide;
    });
    add("an elevation outside its range", [&](sim::Antenna& a) {
      a.receive = table;
      a.receive.table.elevation_rad = kAxis;
    });
    add("a short field", [&](sim::Antenna& a) {
      a.receive = table;
      a.receive.table.field_v = kShort;
    });
    add("a field component above 1e6", [&](sim::Antenna& a) {
      a.receive = table;
      a.receive.table.field_h = kLarge;
    });
    add("an outside value that is not finite", [&](sim::Antenna& a) {
      a.transmit = table;
      a.transmit.table.outside_v = {0.0, std::nan("")};
    });
    add("an empty array",
        [](sim::Antenna& a) { a.array = sim::ReceiveArray{kNone, std::nullopt}; });
    add("65 array rows",
        [](sim::Antenna& a) { a.array = sim::ReceiveArray{kSixtyFive, std::nullopt}; });
    add("an array row that is not finite",
        [](sim::Antenna& a) { a.array = sim::ReceiveArray{kNan, std::nullopt}; });
    add("a transmit offset above FLT_MAX", [](sim::Antenna& a) {
      a.array = sim::ReceiveArray{kOneRow, std::array<double, 3>{1.0e39, 0.0, 0.0}};
    });
    add("a zero nominal_rx_jones",
        [](sim::Antenna& a) { a.nominal_rx_jones = {{{0.0, 0.0}, {0.0, 0.0}}}; });
    const sim::Antenna applied = both(gaussian());
    const sim::SimulatorConfig config = configured(base, applied);
    const std::vector<Dwell> reference = fresh(config, tracks, 3, "refusals");
    Simulator simulator;
    ok(simulator.setup(config), simulator, "setup");
    ok(simulator.update_targets(tracks.update()), simulator, "targets");
    ok(simulator.execute(), simulator, "dwell 0");
    for (const auto& [name, antenna] : bad) {
      Simulator other;
      const Status at_setup = other.setup(configured(base, antenna));
      require(!is_ok(at_setup), name + ": setup() accepted it");
      const std::string expected = refusal_text(at_setup, other);
      const Status status = simulator.update_antenna(antenna);
      const std::string got = refusal_text(status, simulator);
      std::string mismatch = name;
      mismatch.append(": update_antenna refused it with ").append(got);
      mismatch.append(", setup() with ").append(expected);
      require(got == expected, mismatch);
      require(!storage_of(simulator).has_pending, name + ": a refused update is pending");
      std::printf("%s: refused as setup() refuses it (%s, %s)\n",
                  name.c_str(),
                  expected.c_str(),
                  simulator.last_error().message);
    }
    ok(simulator.execute(), simulator, "dwell 1 after the refusals");
    in_place(simulator, "dwell 1 after the refusals");
    same(typed_dwell(simulator), reference[1], "dwell 1 after the refusals");
    // A refused update leaves a pending one pending.
    const sim::Antenna sinc_antenna = both(sinc(0.5, 0.6));
    ok(simulator.update_antenna(sinc_antenna), simulator, "a valid update");
    require(!is_ok(simulator.update_antenna(bad.front().second)), "the bad update was accepted");
    ok(simulator.execute(), simulator, "dwell 2 after a refused second update");
    rebuilt(simulator, kPatterns, "dwell 2 after a refused second update");
    same(typed_dwell(simulator),
         fresh(configured(base, sinc_antenna), tracks, 3, "sinc")[2],
         "dwell 2 after a refused second update");
    std::printf("%zu antenna refusals match setup(); a pending update survives a refusal\n",
                bad.size());

    // Rules between parts, refused by execute() as setup() refuses them. Each refusal keeps the
    // last dwell, its report and the pending update; the next execute() is refused alike; then
    // the applied antenna re-sent runs in place, and a valid change rebuilds.
    struct Rule {
      std::string name;
      sim::SimulatorConfig config;  ///< the applied configuration
      sim::Antenna refused;         ///< an antenna execute() refuses with it
      sim::Antenna valid;           ///< a change it accepts
      bool released = false;        ///< refused at prepare: the pipeline is released
    };
    sim::Antenna table_jones = both(table);
    table_jones.nominal_rx_jones = kH;
    sim::Antenna jones_scalar = both(isotropic());
    jones_scalar.nominal_rx_jones = kH;
    sim::SimulatorConfig direct = configured(base, both(isotropic()));
    direct.advanced.synthesis.direct_path = true;
    static const std::vector<std::array<double, 3>> kElement{{0.0, 0.0, 0.0}};
    direct.antenna.array = sim::ReceiveArray{kElement, std::array<double, 3>{0.1, 0.0, 0.0}};
    sim::Antenna direct_polarized = both(polarized({.kind = sim::PolarizationKind::h}));
    direct_polarized.array = direct.antenna.array;
    sim::Antenna direct_valid = direct.antenna;
    direct_valid.transmit.power_gain = 500.0;
    sim::SimulatorConfig tight = configured(base, both(isotropic()));
    tight.advanced.device_memory_budget_bytes = kTightBudget;
    tight.advanced.pulses_per_block = 64;
    const Grid big(1024, 1024, 2.5);
    sim::Antenna big_table = both(big.pattern());
    big_table.nominal_rx_jones = kH;
    static const std::vector<std::array<double, 3>> kSixtyFour = [] {
      std::vector<std::array<double, 3>> rows;
      rows.reserve(64);
      for (int i = 0; i < 64; ++i) rows.push_back({0.0, 0.01 * i, 0.0});
      return rows;
    }();
    sim::Antenna many = both(isotropic());
    many.array = sim::ReceiveArray{kSixtyFour, std::nullopt};
    const std::vector<Rule> rules{
        {"nominal_rx_jones with two isotropic antennas",
         configured(base, both(isotropic())),
         jones_scalar,
         both(isotropic(500.0))},
        {"a table without nominal_rx_jones",
         configured(base, both(isotropic())),
         both(table),
         table_jones},
        {"the direct path with a polarized pattern", direct, direct_polarized, direct_valid},
        {"two 1024 by 1024 tables over the device budget", tight, big_table, table_jones, true},
        {"64 channels over the device budget", tight, many, both(isotropic(500.0)), true}};
    for (const Rule& rule : rules) {
      Simulator other;
      sim::SimulatorConfig at_setup_config = rule.config;
      at_setup_config.antenna = rule.refused;
      const Status at_setup = other.setup(at_setup_config);
      require(!is_ok(at_setup), rule.name + ": setup() accepted it");
      const std::string expected = refusal_text(at_setup, other);
      Simulator s;
      ok(s.setup(rule.config), s, rule.name + ": setup");
      ok(s.update_targets(tracks.update()), s, rule.name + ": targets");
      ok(s.execute(), s, rule.name + ": dwell 0");
      ok(s.update_antenna(rule.refused), s, rule.name + ": update_antenna");
      const Dwell last = typed_dwell(s);
      for (int attempt = 0; attempt < 2; ++attempt) {
        const Status status = s.execute();
        const std::string got = refusal_text(status, s);
        std::string mismatch = rule.name;
        mismatch.append(": execute() refused it with ").append(got);
        mismatch.append(", setup() with ").append(expected);
        require(got == expected, mismatch);
        kept(s, last, sim::DwellRoute::in_place, "", rule.name);
      }
      std::printf("%s: execute() refuses it as setup() does (%s: %s)\n",
                  rule.name.c_str(),
                  expected.c_str(),
                  s.last_error().message);
      // The applied antenna again: in place, unless the refusal at prepare released the
      // pipeline. Dwell 1 equals that of a Simulator without the update.
      ok(s.update_antenna(rule.config.antenna), s, rule.name + ": the applied antenna");
      ok(s.execute(), s, rule.name + ": dwell 1");
      if (rule.released)
        rebuilt(s, "no prepared pipeline (a refusal released it)", rule.name + ": dwell 1");
      else
        in_place(s, rule.name + ": dwell 1");
      same(typed_dwell(s), fresh(rule.config, tracks, 2, rule.name)[1], rule.name + ": dwell 1");
      // A valid change rebuilds and equals a Simulator set up with it.
      ok(s.update_antenna(rule.valid), s, rule.name + ": a valid update");
      ok(s.execute(), s, rule.name + ": dwell 2");
      sim::SimulatorConfig valid = rule.config;
      valid.antenna = rule.valid;
      same(typed_dwell(s), fresh(valid, tracks, 3, rule.name)[2], rule.name + ": dwell 2");
    }
    // Caller storage too small for more channels: refused before anything changes ("storage").
    {
      static const std::vector<std::array<double, 3>> kFour{{0.0, -0.0225, 0.0},
                                                            {0.0, -0.0075, 0.0},
                                                            {0.0, 0.0075, 0.0},
                                                            {0.0, 0.0225, 0.0}};
      sim::Antenna four = applied;
      four.array = sim::ReceiveArray{kFour, std::nullopt};
      const std::size_t bytes = std::size_t{64} * 256 * 8;
      void* buffer = nullptr;
      require(cudaMalloc(&buffer, bytes) == cudaSuccess, "cudaMalloc");
      Simulator s;
      ok(s.setup(config), s, "storage: setup");
      ok(s.update_targets(tracks.update()), s, "storage: targets");
      ok(s.set_output_storage({buffer, bytes, Device::cuda}), s, "storage: set_output_storage");
      ok(s.execute(), s, "storage: dwell 0");
      const Dwell last = typed_dwell(s);
      ok(s.update_antenna(four), s, "storage: four channels");
      const Status status = s.execute();
      require(status.code == StatusCode::invalid_argument &&
                  std::string(s.last_error().path) == "storage",
              "storage: four channels in one channel's storage were not refused at storage");
      kept(s, last, sim::DwellRoute::in_place, "", "storage");
      ok(s.set_output_storage({}), s, "storage: library storage");
      ok(s.execute(), s, "storage: dwell 1");
      rebuilt(s, kArray, "storage: dwell 1");
      sim::SimulatorConfig with_four = config;
      with_four.antenna = four;
      same(typed_dwell(s), fresh(with_four, tracks, 2, "storage")[1], "storage: dwell 1");
      (void)cudaFree(buffer);
      std::printf("caller storage too small for four channels: refused, then run\n");
    }
  }

  void interaction() {
    Base base;
    const Long tracks(base);
    const sim::Antenna start = both(isotropic());
    const sim::Antenna analytic = both(gaussian());
    const sim::SimulatorConfig config = configured(base, start);
    // An update before the first dwell rebuilds; the dwell equals a Simulator set up with it.
    {
      Simulator s;
      ok(s.setup(config), s, "first: setup");
      ok(s.update_antenna(analytic), s, "first: update_antenna");
      ok(s.update_targets(tracks.update()), s, "first: targets");
      ok(s.execute(), s, "first: dwell 0");
      rebuilt(s, kPatterns, "an antenna before the first dwell");
      same(typed_dwell(s),
           fresh(configured(base, analytic), tracks, 1, "first").front(),
           "an antenna before the first dwell");
      std::printf("an antenna before the first dwell: rebuilt, equal to a setup() with it\n");
    }
    // Two updates before one dwell: the later one applies, and the earlier one's table
    // storage is released when it is replaced.
    {
      const Grid grid(40, 30, 3.0);
      sim::Antenna table = both(grid.pattern());
      table.nominal_rx_jones = kH;
      Simulator s;
      ok(s.setup(config), s, "two: setup");
      ok(s.update_targets(tracks.update()), s, "two: targets");
      ok(s.execute(), s, "two: dwell 0");
      ok(s.update_antenna(table), s, "two: a table");
      const detail::TableStorage first = storage_of(s);
      require(first.has_pending && first.pending[0].lock() != nullptr, "two: no table pending");
      ok(s.update_antenna(analytic), s, "two: analytic");
      for (const auto& field : first.pending)
        require(field.expired(), "two: the replaced update's table is still held");
      ok(s.execute(), s, "two: dwell 1");
      rebuilt(s, kPatterns, "two updates");
      same(typed_dwell(s),
           fresh(configured(base, analytic), tracks, 2, "two")[1],
           "two updates before one dwell");
      std::printf("two updates before one dwell: the later applies, the earlier is released\n");
    }
    // Two updates with the same new table grid (from other storage) before one dwell: the
    // second shares the pending storage of the first, and the dwell applies it.
    {
      const Grid applied_grid(3, 2, 2.0), next(40, 30, 3.0), next_copy(40, 30, 3.0);
      sim::Antenna applied = both(applied_grid.pattern()), table = both(next.pattern()),
                   copy = both(next_copy.pattern());
      applied.nominal_rx_jones = table.nominal_rx_jones = copy.nominal_rx_jones = kH;
      Simulator s;
      ok(s.setup(configured(base, applied)), s, "pending: setup");
      ok(s.update_targets(tracks.update()), s, "pending: targets");
      ok(s.execute(), s, "pending: dwell 0");
      const detail::TableStorage before = storage_of(s);
      ok(s.update_antenna(table), s, "pending: the table");
      const detail::TableStorage first = storage_of(s);
      ok(s.update_antenna(copy), s, "pending: the same table from other storage");
      const detail::TableStorage second = storage_of(s);
      for (std::size_t f = 0; f < 4; ++f) {
        require(second.has_pending && second.pending[f].lock() != nullptr &&
                    second.pending[f].lock() == first.pending[f].lock(),
                "pending: an equal table grid does not share the pending storage");
        require(second.pending[f].lock() != before.applied[f].lock(),
                "pending: the new table grid shares the applied storage");
      }
      ok(s.execute(), s, "pending: dwell 1");
      rebuilt(s, kPatterns, "pending: dwell 1");
      const detail::TableStorage after = storage_of(s);
      for (std::size_t f = 0; f < 4; ++f)
        require(after.applied[f].lock() == first.pending[f].lock(),
                "pending: the applied grid is not the pending one");
      same(typed_dwell(s),
           fresh(configured(base, table), tracks, 2, "pending")[1],
           "two updates with the same new table before one dwell");
      std::printf("two updates with the same new table: the second shares the pending storage\n");
    }
    // With every other update in one dwell: a pulse count within the capacity, a waveform, a
    // gain, a beam, targets and platform knots.
    {
      static const std::vector<std::array<double, 2>> kChips = [] {
        std::vector<std::array<double, 2>> chips;
        chips.reserve(13);
        for (int j = 0; j < 13; ++j)
          chips.push_back({std::cos(0.4 * j * j), std::sin(0.4 * j * j)});
        return chips;
      }();
      sim::SimulatorConfig full = config;
      full.capacity.max_pulses = 128;
      full.receiver.gain = 2.0;
      std::vector<sim::Platform> platforms(1);
      platforms.front().trajectory = tracks.platform();
      full.platforms = platforms;
      std::vector<std::vector<std::array<double, 3>>> moved = tracks.positions;
      for (auto& rows : moved)
        for (auto& row : rows) row[0] += 4.0;
      std::vector<sim::TargetTrajectory> moved_list = tracks.list;
      for (std::size_t n = 0; n < moved_list.size(); ++n) moved_list[n].position_m = moved[n];
      std::vector<std::array<double, 3>> platform_moved = tracks.platform_position;
      for (auto& row : platform_moved) row[1] += 1.0;
      const auto others = [&](Simulator& s) {
        sim::Timing timing = base.timing();
        timing.pulses = 96;
        ok(s.update_timing(timing), s, "a pulse count");
        sim::Waveform waveform = base.waveform();
        waveform.chips = kChips;
        ok(s.update_waveform(waveform), s, "chips");
        sim::Receiver receiver = full.receiver;
        receiver.gain = 3.0;
        ok(s.update_receiver(receiver), s, "a gain");
        ok(s.update_beam({0.05, 0.02}), s, "a beam");
        ok(s.update_targets({{Epoch{kEpoch}, tracks.times}, moved_list}), s, "targets");
        ok(s.update_platform({{Epoch{kEpoch}, tracks.times}, platform_moved, {}, {}}), s, "knots");
      };
      const auto run = [&](const sim::SimulatorConfig& c, bool update) {
        Simulator s;
        ok(s.setup(c), s, "combined: setup");
        ok(s.update_targets(tracks.update()), s, "combined: targets");
        ok(s.execute(), s, "combined: dwell 0");
        others(s);
        if (update) ok(s.update_antenna(analytic), s, "combined: update_antenna");
        ok(s.execute(), s, "combined: dwell 1");
        if (update)
          rebuilt(s, kPatterns, "combined");
        else
          in_place(s, "combined reference");
        return typed_dwell(s);
      };
      sim::SimulatorConfig with_analytic = full;
      with_analytic.antenna = analytic;
      const Dwell typed = run(full, true);
      require(typed.pulses == 96, "combined: the pulse count was not applied");
      same(typed, run(with_analytic, false), "an antenna with every other update");
      std::printf(
          "an antenna with a pulse count, waveform, gain, beam, targets and knots: "
          "rebuilt, equal to a Simulator set up with it\n");
    }
    // A beam set while the patterns are isotropic (ignored) is used once they are analytic.
    {
      const sim::Beam beam{0.15, 0.05};
      Simulator s;
      ok(s.setup(config), s, "beam: setup");
      ok(s.update_targets(tracks.update()), s, "beam: targets");
      ok(s.execute(), s, "beam: dwell 0");
      ok(s.update_beam(beam), s, "beam: update_beam");
      ok(s.execute(), s, "beam: dwell 1");
      in_place(s, "a beam with isotropic patterns");
      same(typed_dwell(s), fresh(config, tracks, 2, "beam")[1], "a beam with isotropic patterns");
      ok(s.update_antenna(analytic), s, "beam: update_antenna");
      ok(s.execute(), s, "beam: dwell 2");
      rebuilt(s, kPatterns, "an analytic antenna after the beam");
      const Dwell typed = typed_dwell(s);
      // The reference: analytic from setup(), the beam set before its first dwell.
      Simulator steered;
      ok(steered.setup(configured(base, analytic)), steered, "beam: reference setup");
      ok(steered.update_beam(beam), steered, "beam: reference beam");
      ok(steered.update_targets(tracks.update()), steered, "beam: reference targets");
      for (int k = 0; k < 3; ++k) ok(steered.execute(), steered, "beam: reference dwell");
      same(typed, typed_dwell(steered), "the beam set while isotropic");
      require(typed.iq != fresh(configured(base, analytic), tracks, 3, "unsteered")[2].iq,
              "the beam set while isotropic was not used");
      std::printf(
          "a beam set with isotropic patterns steers the analytic ones of a later "
          "update\n");
    }
    // In-place changes after an antenna update, against the same dwells rebuilt.
    {
      sim::SimulatorConfig gained = config;
      gained.receiver.gain = 2.0;
      gained.capacity.max_pulses = 128;
      const std::vector<std::function<void(Simulator&)>> steps{
          [&](Simulator& s) { ok(s.update_antenna(analytic), s, "antenna"); },
          [&](Simulator& s) { ok(s.update_beam({0.1, 0.03}), s, "beam"); },
          [&](Simulator& s) {
            sim::Receiver receiver = gained.receiver;
            receiver.gain = 4.0;
            ok(s.update_receiver(receiver), s, "gain");
          },
          [&](Simulator& s) {
            sim::Waveform waveform = base.waveform();
            waveform.carrier_hz = 9.6e9;
            ok(s.update_waveform(waveform), s, "carrier");
          },
          [&](Simulator& s) {
            sim::Timing timing = base.timing();
            timing.prf_hz = 12000.0;
            ok(s.update_timing(timing), s, "PRF");
          },
          [&](Simulator& s) {
            sim::Timing timing = base.timing();
            timing.prf_hz = 12000.0;
            timing.pulses = 100;
            ok(s.update_timing(timing), s, "pulse count");
          }};
      const auto run = [&](bool rebuild) {
        Simulator s;
        ok(s.setup(gained), s, "after: setup");
        probe(s, {.force_rebuild = rebuild, .record_ids = true});
        ok(s.update_targets(tracks.update()), s, "after: targets");
        ok(s.execute(), s, "after: dwell 0");
        std::vector<std::pair<Dwell, detail::DwellRecord>> dwells;
        for (std::size_t k = 0; k < steps.size(); ++k) {
          steps[k](s);
          ok(s.execute(), s, "after: dwell " + std::to_string(k + 1));
          if (!rebuild) {
            if (k == 0)
              rebuilt(s, kPatterns, "after: the antenna");
            else
              in_place(s, "after: dwell " + std::to_string(k + 1));
          }
          dwells.emplace_back(typed_dwell(s), record_of(s));
        }
        return dwells;
      };
      const auto typed = run(false), forced = run(true);
      for (std::size_t k = 0; k < typed.size(); ++k) {
        const std::string label = "after an antenna update, dwell " + std::to_string(k + 1);
        same(typed[k].first, forced[k].first, label + " against rebuilt");
        require(typed[k].second.collection_id == forced[k].second.collection_id &&
                    typed[k].second.id_offset == forced[k].second.id_offset &&
                    typed[k].second.transmission_ids == forced[k].second.transmission_ids,
                label + ": the identity differs");
        if (k) require(typed[k].first.iq != typed[k - 1].first.iq, label + ": changed nothing");
      }
      std::printf("beam, gain, carrier, PRF and pulse count in place after an antenna update\n");
    }
    // setup() discards a pending update.
    {
      Simulator s;
      ok(s.setup(config), s, "setup: setup");
      ok(s.update_antenna(analytic), s, "setup: update_antenna");
      require(storage_of(s).has_pending, "setup: no update pending");
      ok(s.setup(config), s, "setup: setup again");
      require(!storage_of(s).has_pending, "setup: the update survived setup()");
      ok(s.update_targets(tracks.update()), s, "setup: targets");
      ok(s.execute(), s, "setup: dwell 0");
      in_place(s, "setup: dwell 0 (a restage with the targets)");
      same(typed_dwell(s), fresh(config, tracks, 1, "setup").front(), "setup: dwell 0");
      std::printf("setup() discards a pending antenna update\n");
    }
  }

  // Resident set size of this process, bytes (VmRSS).
  std::size_t resident_bytes() {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line))
      if (line.starts_with("VmRSS:")) return std::stoull(line.substr(6)) * 1024;
    throw std::runtime_error("no VmRSS in /proc/self/status");
  }

  void memory() {
    // A fixed mmap threshold: every grid-sized allocation is mapped and unmapped on its own,
    // so freed grids leave the resident set (glibc otherwise raises the threshold after the
    // first free and keeps later grids in its heap, which moves the resident size once).
    require(mallopt(M_MMAP_THRESHOLD, 1 << 20) == 1, "mallopt");
    Base base;
    const Long tracks(base);
    // Two 1024 by 1024 grids, sent alternately to both patterns: every update differs from the
    // applied grid, so each holds new storage.
    const Grid even(1024, 1024, 2.0), odd(1024, 1024, 3.0);
    const auto table = [](const Grid& grid) {
      sim::Antenna antenna = both(grid.pattern());
      antenna.nominal_rx_jones = kH;
      return antenna;
    };
    const std::size_t grid_bytes = std::size_t{1024} * 1024 * 16;  // one field of one pattern
    Simulator s;
    ok(s.setup(configured(base, table(even))), s, "setup");
    ok(s.update_targets(tracks.update()), s, "targets");
    ok(s.execute(), s, "dwell 0");
    std::vector<std::size_t> resident;
    for (int i = 1; i <= 6; ++i) {
      const std::string label = "replacement " + std::to_string(i);
      const detail::TableStorage before = storage_of(s);
      ok(s.update_antenna(table(i % 2 ? odd : even)), s, label + ": update_antenna");
      const detail::TableStorage pending = storage_of(s);
      for (std::size_t f = 0; f < 4; ++f)
        require(pending.pending[f].lock() && pending.pending[f].lock() != before.applied[f].lock(),
                label + ": the update does not hold new storage");
      ok(s.execute(), s, label + ": dwell");
      rebuilt(s, kPatterns, label);
      const detail::TableStorage after = storage_of(s);
      for (std::size_t f = 0; f < 4; ++f) {
        require(before.applied[f].expired(), label + ": the replaced grid is still held");
        require(after.applied[f].lock() == pending.pending[f].lock(),
                label + ": the applied grid is not the update's");
      }
      resident.push_back(resident_bytes());
      std::printf("%s: resident %.1f MiB\n",
                  label.c_str(),
                  static_cast<double>(resident.back()) / 1048576.0);
    }
    // A leak of the replaced storage would add 4 grids (64 MiB) per replacement.
    const std::size_t settled = resident[0];
    for (std::size_t i = 1; i < resident.size(); ++i)
      require(resident[i] <= settled + grid_bytes,
              "replacement " + std::to_string(i + 1) + ": resident memory grew by " +
                  std::to_string((resident[i] - settled) / 1048576) + " MiB");
    same(typed_dwell(s),
         fresh(configured(base, table(even)), tracks, 7, "memory")[6],
         "the last dwell against a Simulator set up with its table");
  }

  const std::map<std::string, std::function<void()>> kChecks{{"antenna.patterns", patterns},
                                                             {"antenna.array", array},
                                                             {"antenna.unchanged", unchanged},
                                                             {"antenna.refusals", refusals},
                                                             {"antenna.interaction", interaction},
                                                             {"antenna.memory", memory}};
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 || !kChecks.contains(argv[1])) {
    std::fprintf(stderr, "usage: %s CHECK\n", argv[0]);
    return 2;
  }
  try {
    kChecks.at(argv[1])();
    std::printf("simulator.%s: PASS\n", argv[1]);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "simulator.%s: FAIL: %s\n", argv[1], error.what());
    return 1;
  }
}
