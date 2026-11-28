// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Checks of curf.land_clutter.clutter: grid, refusals, carrier layout, determinism,
 * sigma0, amplitude statistics, internal motion and receive-span culling.
 *
 * The keyed draws are fixed, so each check is deterministic.
 */
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdarg>
#include <cstring>
#include <curf/core/constants.hpp>
#include <functional>
#include <limits>
#include <map>
#include <numbers>
#include <string>
#include <vector>

#include "mechanism_support.hpp"
#include "reference.hpp"

namespace {
  using namespace land_clutter_test;
  using curf::land_clutter::enumerate_patches;
  using curf::land_clutter::LatticeIndex;

  std::string format(const char* pattern, ...) __attribute__((format(printf, 1, 2)));
  std::string format(const char* pattern, ...) {
    char buffer[4096];
    va_list arguments;
    va_start(arguments, pattern);
    std::vsnprintf(buffer, sizeof(buffer), pattern, arguments);
    va_end(arguments);
    return buffer;
  }

  // A one-region config; `region` is the YAML flow mapping of the region's other fields.
  std::string config(const std::string& shape,
                     const std::string& terrain,
                     const std::string& extra,
                     long long max_patches = 100000) {
    return format("max_patches: %lld\nregions:\n- {shape: %s, terrain: %s%s%s}\n",
                  max_patches,
                  shape.c_str(),
                  terrain.c_str(),
                  extra.empty() ? "" : ", ",
                  extra.c_str());
  }

  std::string rectangle(double x0, double y0, double x1, double y1) {
    return format("{polygon: [[%.17g, %.17g], [%.17g, %.17g], [%.17g, %.17g], [%.17g, %.17g]]}",
                  x0,
                  y0,
                  x1,
                  y0,
                  x1,
                  y1,
                  x0,
                  y1);
  }

  const std::string kUnitTable = "{sigma0_table: {grazing_deg: [0, 90], sigma0_db: [0, 0]}}";
  const std::string kGammaZero = "{gamma_db: 0}";

  double norm2(c64 value) {
    return static_cast<double>(value.real()) * value.real() +
           static_cast<double>(value.imag()) * value.imag();
  }

  bool same_bits(const double& a, const double& b) {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
  }
  bool same_c64(const c64& a, const c64& b) { return std::memcmp(&a, &b, sizeof(c64)) == 0; }

  // ---------------------------------------------------------------- grid reference

  struct ShapeCase {
    std::string name, shape;
    double spacing;
    bool annulus;
    double cx, cy, rmin, rmax, az_min, az_span;  // annulus
    std::vector<std::array<double, 2>> polygon;
  };

  bool reference_contains(const ShapeCase& c, double x, double y) {
    if (c.annulus) {
      const double dx = x - c.cx, dy = y - c.cy, r2 = dx * dx + dy * dy;
      if (r2 < c.rmin * c.rmin || r2 > c.rmax * c.rmax) return false;
      if (c.az_span >= 360) return true;
      double rel = std::fmod(std::atan2(dy, dx) * (180.0 / std::numbers::pi) - c.az_min, 360.0);
      if (rel < 0) rel += 360.0;
      return rel <= c.az_span;
    }
    bool inside = false;
    const std::size_t n = c.polygon.size();
    for (std::size_t k = 0; k < n; ++k) {
      const auto& a = c.polygon[k];
      const auto& b = c.polygon[(k + 1) % n];
      if ((a[1] > y) != (b[1] > y) && a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]) > x)
        inside = !inside;
    }
    return inside;
  }

  // Brute force over the bounding box of the whole shape (circle for an annulus).
  std::vector<LatticeIndex> reference_patches(const ShapeCase& c) {
    double x0, x1, y0, y1;
    if (c.annulus) {
      x0 = c.cx - c.rmax, x1 = c.cx + c.rmax, y0 = c.cy - c.rmax, y1 = c.cy + c.rmax;
    } else {
      x0 = y0 = 1e300, x1 = y1 = -1e300;
      for (const auto& v : c.polygon) {
        x0 = std::min(x0, v[0]), x1 = std::max(x1, v[0]);
        y0 = std::min(y0, v[1]), y1 = std::max(y1, v[1]);
      }
    }
    const double d = c.spacing;
    std::vector<LatticeIndex> out;
    for (long j = static_cast<long>(std::floor(y0 / d)) - 3;
         j <= static_cast<long>(std::ceil(y1 / d)) + 3;
         ++j)
      for (long i = static_cast<long>(std::floor(x0 / d)) - 3;
           i <= static_cast<long>(std::ceil(x1 / d)) + 3;
           ++i)
        if (reference_contains(c,
                               (static_cast<double>(i) + 0.5) * d,
                               (static_cast<double>(j) + 0.5) * d))
          out.push_back({static_cast<std::int32_t>(i), static_cast<std::int32_t>(j)});
    return out;
  }

  ShapeCase annulus_case(std::string name,
                         double cx,
                         double cy,
                         double rmin,
                         double rmax,
                         double az_min,
                         double az_max,
                         double d,
                         bool azimuth = true) {
    ShapeCase c{};
    c.name = std::move(name);
    c.annulus = true;
    c.cx = cx, c.cy = cy, c.rmin = rmin, c.rmax = rmax, c.az_min = az_min;
    c.az_span = azimuth ? az_max - az_min : 360.0;
    c.spacing = d;
    c.shape = azimuth ? format(
                            "{annulus: {center_m: [%.17g, %.17g], range_m: [%.17g, %.17g], "
                            "azimuth_deg: [%.17g, %.17g]}}",
                            cx,
                            cy,
                            rmin,
                            rmax,
                            az_min,
                            az_max)
                      : format("{annulus: {center_m: [%.17g, %.17g], range_m: [%.17g, %.17g]}}",
                               cx,
                               cy,
                               rmin,
                               rmax);
    return c;
  }

  ShapeCase polygon_case(std::string name, std::vector<std::array<double, 2>> vertices, double d) {
    ShapeCase c{};
    c.name = std::move(name);
    c.annulus = false;
    c.polygon = std::move(vertices);
    c.spacing = d;
    c.shape = "{polygon: [";
    for (std::size_t k = 0; k < c.polygon.size(); ++k)
      c.shape += format("%s[%.17g, %.17g]", k ? ", " : "", c.polygon[k][0], c.polygon[k][1]);
    c.shape += "]}";
    return c;
  }

  std::vector<ShapeCase> shape_cases() {
    std::vector<ShapeCase> cases;
    cases.push_back(annulus_case("full ring", 3.3, -7.1, 20, 75, 0, 0, 1.7, false));
    cases.push_back(annulus_case("60 deg sector", 0, 0, 100, 400, 10, 70, 3.0));
    cases.push_back(annulus_case("wrapping sector [350, 370]", 12.5, 4.0, 50, 120, 350, 370, 1.0));
    cases.push_back(annulus_case("sector with rmin 0", 0, 0, 0, 60, -45, 45, 0.9));
    cases.push_back(
        polygon_case("rectangle", {{0.3, -20.1}, {100.3, -20.1}, {100.3, 29.9}, {0.3, 29.9}}, 1.0));
    cases.push_back(polygon_case("triangle", {{0, 0}, {50, 5}, {10, 40}}, 0.7));
    cases.push_back(
        polygon_case("concave L", {{0, 0}, {40, 0}, {40, 10}, {10, 10}, {10, 30}, {0, 30}}, 1.3));
    std::vector<std::array<double, 2>> star;
    for (int k = 0; k < 10; ++k) {
      const double radius = k % 2 ? 20.0 : 50.0, angle = std::numbers::pi * k / 5.0;
      star.push_back({radius * std::cos(angle), radius * std::sin(angle)});
    }
    cases.push_back(polygon_case("star", star, 1.1));
    return cases;
  }

  int grid_counts() {
    CheckLog log;
    for (const ShapeCase& c : shape_cases()) {
      Model model;
      Status status =
          model.create(config(c.shape, kGammaZero, format("patch_spacing_m: %.17g", c.spacing)));
      if (is_ok(status)) status = model.bind();
      if (!is_ok(status)) {
        log.expect(false, c.name + ": " + model.message);
        continue;
      }
      std::vector<LatticeIndex> found;
      enumerate_patches(model.clutter->spec().regions[0], c.spacing, -1, &found);
      const std::vector<LatticeIndex> expected = reference_patches(c);
      bool equal = found.size() == expected.size();
      for (std::size_t k = 0; equal && k < found.size(); ++k)
        equal = found[k].i == expected[k].i && found[k].j == expected[k].j;
      std::printf("%s %s: %zu patches (reference %zu)\n",
                  equal ? "ok  " : "FAIL",
                  c.name.c_str(),
                  found.size(),
                  expected.size());
      log.expect(equal, c.name + " lattice list");
      log.expect(model.clutter->region_counts()[0] == static_cast<std::int64_t>(found.size()),
                 c.name + " bind count");
      if (c.name == "rectangle") log.expect(found.size() == 5000, "rectangle has 100 x 50 patches");
    }
    return log.result();
  }

  int auto_spacing() {
    CheckLog log;
    const ShapeCase c = polygon_case("triangle", {{0, 0}, {50, 5}, {10, 40}}, 0);
    {
      Model model;
      model.waveform.forms = {FakeWaveform::rectangular(1.3e-7, 1e8)};
      Status status = model.create(config(c.shape, kGammaZero, ""));
      if (is_ok(status)) status = model.bind();
      log.expect(is_ok(status), "pulsed auto spacing binds: " + model.message);
      if (is_ok(status)) {
        const double d = model.clutter->regions()[0].spacing_m;
        log.expect(d == curf::kSpeedOfLight / (2.0 * 1e8), format("pulsed d = %.17g", d));
        ShapeCase sized = c;
        sized.spacing = d;
        log.expect(model.clutter->region_counts()[0] ==
                       static_cast<std::int64_t>(reference_patches(sized).size()),
                   "pulsed count equals the brute force");
      }
    }
    {
      Model model;
      model.timeline.description.domain = Domain::dechirped;
      model.waveform.forms = {FakeWaveform::rectangular(4e-5, 1.5e8),
                              FakeWaveform::rectangular(4e-5, 3e8)};
      Status status = model.create(config(c.shape, kGammaZero, ""));
      if (is_ok(status)) status = model.bind();
      log.expect(is_ok(status), "FMCW auto spacing binds: " + model.message);
      if (is_ok(status)) {
        const double d = model.clutter->regions()[0].spacing_m;
        log.expect(d == curf::kSpeedOfLight / (2.0 * 3e8), format("FMCW d = %.17g (largest B)", d));
        ShapeCase sized = c;
        sized.spacing = d;
        log.expect(model.clutter->region_counts()[0] ==
                       static_cast<std::int64_t>(reference_patches(sized).size()),
                   "FMCW count equals the brute force");
      }
    }
    return log.result();
  }

  // ---------------------------------------------------------------- refusals

  Params list_param(const Params* data, std::size_t size) {
    Params p{};
    p.kind = ParamKind::list;
    p.value.list = {data, size};
    return p;
  }
  Params object_param(const ParamEntry* data, std::size_t size) {
    Params p{};
    p.kind = ParamKind::object;
    p.value.object = {data, size};
    return p;
  }

  int refusals() {
    CheckLog log;
    struct Case {
      std::string name, yaml;
      StatusCode code;
      std::string prefix;  // empty: a schema refusal (parse fails)
      std::function<void(Model&)> setup;
    };
    const std::string square = rectangle(0, 0, 10, 10);
    const std::string spacing = "patch_spacing_m: 1";
    const auto gamma = [](Model&) {};
    const auto carrier77 = [](Model& m) { m.timeline.description.carrier_hz = 77e9; };
    std::vector<Case> cases{
        {"polygon with 2 vertices",
         config("{polygon: [[0, 0], [1, 0]]}", kGammaZero, spacing),
         StatusCode::invalid_argument,
         "",
         gamma},
        {"bowtie",
         config("{polygon: [[0, 0], [10, 10], [10, 0], [0, 10]]}", kGammaZero, spacing),
         StatusCode::invalid_argument,
         "$.params.regions[0].shape.polygon: edges",
         gamma},
        {"repeated vertex",
         config("{polygon: [[0, 0], [10, 0], [10, 0], [0, 10]]}", kGammaZero, spacing),
         StatusCode::invalid_argument,
         "$.params.regions[0].shape.polygon: consecutive vertices",
         gamma},
        {"collinear",
         config("{polygon: [[0, 0], [5, 0], [10, 0]]}", kGammaZero, spacing),
         StatusCode::invalid_argument,
         "$.params.regions[0].shape.polygon: edges 1 and 2 overlap",
         gamma},
        {"zero area",
         config("{polygon: [[0, 0], [10, 0], [10, 10], [0, 10], [10, 0]]}", kGammaZero, spacing),
         StatusCode::invalid_argument,
         "$.params.regions[0].shape.polygon: edges",
         gamma},
        {"annulus min < 0",
         config("{annulus: {center_m: [0, 0], range_m: [-1, 10]}}", kGammaZero, spacing),
         StatusCode::invalid_argument,
         "$.params.regions[0].shape.annulus.range_m:",
         gamma},
        {"annulus min >= max",
         config("{annulus: {center_m: [0, 0], range_m: [10, 10]}}", kGammaZero, spacing),
         StatusCode::invalid_argument,
         "$.params.regions[0].shape.annulus.range_m:",
         gamma},
        {"azimuth span 0",
         config("{annulus: {center_m: [0, 0], range_m: [1, 10], azimuth_deg: [10, 10]}}",
                kGammaZero,
                spacing),
         StatusCode::invalid_argument,
         "$.params.regions[0].shape.annulus.azimuth_deg:",
         gamma},
        {"azimuth span 361",
         config("{annulus: {center_m: [0, 0], range_m: [1, 10], azimuth_deg: [0, 361]}}",
                kGammaZero,
                spacing),
         StatusCode::invalid_argument,
         "$.params.regions[0].shape.annulus.azimuth_deg:",
         gamma},
        {"two shapes",
         config(
             "{annulus: {center_m: [0, 0], range_m: [1, 10]}, polygon: [[0, 0], [1, 0], [0, 1]]}",
             kGammaZero,
             spacing),
         StatusCode::invalid_argument,
         "$.params.regions[0].shape: give exactly one",
         gamma},
        {"two terrain kinds",
         config(square, "{preset: urban, gamma_db: -10}", spacing),
         StatusCode::invalid_argument,
         "$.params.regions[0].terrain: give exactly one",
         gamma},
        {"no terrain kind",
         config(square, "{}", spacing),
         StatusCode::invalid_argument,
         "$.params.regions[0].terrain: give exactly one",
         gamma},
        {"unknown preset",
         config(square, "{preset: rural_low_relief}", spacing),
         StatusCode::invalid_argument,
         "",
         gamma},
        {"decreasing table",
         config(square, "{sigma0_table: {grazing_deg: [5, 1], sigma0_db: [-20, -30]}}", spacing),
         StatusCode::invalid_argument,
         "$.params.regions[0].terrain.sigma0_table:",
         gamma},
        {"preset at 77 GHz",
         config(square, "{preset: urban}", spacing),
         StatusCode::not_supported,
         "$.params.regions[0].terrain:",
         carrier77},
        {"wind 0.3 m/s",
         config(square, kGammaZero, spacing + ", wind_mps: 0.3"),
         StatusCode::invalid_argument,
         "$.params.regions[0].wind_mps:",
         gamma},
        {"wind at 77 GHz",
         config(square, kGammaZero, spacing + ", wind_mps: 5"),
         StatusCode::not_supported,
         "$.params.regions[0].wind_mps:",
         carrier77},
        {"rayleigh with shape",
         config(square, kGammaZero, spacing + ", distribution: {family: rayleigh, shape: 1}"),
         StatusCode::invalid_argument,
         "",
         gamma},
        {"k without shape",
         config(square, kGammaZero, spacing + ", distribution: {family: k}"),
         StatusCode::invalid_argument,
         "",
         gamma},
        {"shape <= 0",
         config(square, kGammaZero, spacing + ", distribution: {family: weibull, shape: -1}"),
         StatusCode::invalid_argument,
         "",
         gamma},
        {"weibull shape 0.01 (Gamma(1 + 2/k) overflows)",
         config(square, kGammaZero, spacing + ", distribution: {family: weibull, shape: 0.01}"),
         StatusCode::invalid_argument,
         "",
         gamma},
        {"lognormal sigma 40 (exp underflows)",
         config(square, kGammaZero, spacing + ", distribution: {family: lognormal, shape: 40}"),
         StatusCode::invalid_argument,
         "",
         gamma},
        {"k nu 0.01",
         config(square, kGammaZero, spacing + ", distribution: {family: k, shape: 0.01}"),
         StatusCode::invalid_argument,
         "",
         gamma},
        {"spacing 0",
         config(square, kGammaZero, "patch_spacing_m: 0"),
         StatusCode::invalid_argument,
         "$.regions[0].patch_spacing_m: value must be greater than the minimum",
         gamma},
        {"empty region",
         config("{annulus: {center_m: [0, 0], range_m: [100, 100.5], azimuth_deg: [1, 1.1]}}",
                kGammaZero,
                "patch_spacing_m: 50"),
         StatusCode::invalid_argument,
         "$.params.regions[0]: the region has no patch center",
         gamma},
        {"over the limit",
         "max_patches: 150\nregions:\n- {shape: " + rectangle(0, 0, 10, 10) +
             ", terrain: {gamma_db: 0}, patch_spacing_m: 1}\n"
             "- {shape: " +
             rectangle(20, 0, 30, 10) + ", terrain: {gamma_db: 0}, patch_spacing_m: 1}\n",
         StatusCode::invalid_argument,
         "$.params.regions[1]: patch count 100 brings the total to 200, above max_patches 150",
         gamma},
        {"stepped FD timeline",
         config(square, kGammaZero, spacing),
         StatusCode::not_supported,
         "land clutter supports fast_time and dechirped timelines",
         [](Model& m) { m.timeline.description.domain = Domain::fd_stepped; }},
        {"auto spacing with no bandwidth",
         config(square, kGammaZero, ""),
         StatusCode::invalid_argument,
         "$.params.regions[0].patch_spacing_m: auto spacing needs",
         [](Model& m) { m.waveform.forms = {FakeWaveform::rectangular(1e-6, 0)}; }},
    };
    for (const Case& c : cases) {
      Model model;
      c.setup(model);
      Status status = model.create(c.yaml);
      const bool schema = !model.clutter && model.message.rfind("$", 0) == 0 &&
                          model.message.find(": ") != std::string::npos &&
                          model.message.rfind("$.params", 0) != 0;
      if (is_ok(status)) status = model.bind();
      const bool refused = !is_ok(status);
      bool matched = refused && status.code == c.code;
      if (c.prefix.empty())
        matched = matched && schema;
      else
        matched = matched && model.message.rfind(c.prefix, 0) == 0;
      std::printf("%s %s: %s\n", matched ? "ok  " : "FAIL", c.name.c_str(), model.message.c_str());
      log.expect(matched, c.name);
    }

    // A NaN vertex cannot be written in YAML; build the params by hand.
    {
      const Params v0[] = {real_value(0), real_value(0)};
      const Params v1[] = {real_value(std::numeric_limits<double>::quiet_NaN()), real_value(0)};
      const Params v2[] = {real_value(0), real_value(1)};
      const Params vertices[] = {list_param(v0, 2), list_param(v1, 2), list_param(v2, 2)};
      const ParamEntry shape_entries[] = {{param_string("polygon"), list_param(vertices, 3)}};
      const ParamEntry terrain_entries[] = {{param_string("gamma_db"), real_value(-10)}};
      const ParamEntry region_entries[] = {
          {param_string("shape"), object_param(shape_entries, 1)},
          {param_string("terrain"), object_param(terrain_entries, 1)}};
      const Params regions[] = {object_param(region_entries, 2)};
      const ParamEntry root_entries[] = {{param_string("regions"), list_param(regions, 1)}};
      const Params root = object_param(root_entries, 1);
      IModel* raw = nullptr;
      const Status status = create_model<LandClutter>(raw, root);
      delete raw;
      const std::string message = status.message ? status.message : "";
      const bool matched =
          status.code == StatusCode::invalid_argument &&
          message.rfind("$.params.regions[0].shape.polygon: vertices must be finite", 0) == 0;
      std::printf("%s NaN vertex: %s\n", matched ? "ok  " : "FAIL", message.c_str());
      log.expect(matched, "NaN vertex");
    }
    return log.result();
  }

  int contract_info() {
    CheckLog log;
    const ModelInfo info = curf::land_clutter::clutter_info();
    log.expect(std::string(info.type_name) == "curf.land_clutter.clutter", "type name");
    log.expect(std::string(info.interface_id) == "IScatteringMechanism", "interface");
    log.expect(info.interface_major == 1 && info.interface_minor == 1, "interface version 1.1");
    log.expect(info.capabilities == 0 && !(info.capabilities & kMechanismProvidesTruth),
               "no kMechanismProvidesTruth");
    log.expect(std::string(curf::land_clutter::kClutterSlots[0].name) == "timeline" &&
                   std::string(curf::land_clutter::kClutterSlots[0].interface_id) == "ITimeline" &&
                   std::string(curf::land_clutter::kClutterSlots[1].name) == "waveform" &&
                   std::string(curf::land_clutter::kClutterSlots[1].interface_id) == "IWaveform",
               "slots timeline and waveform");
    Model model;
    Status status = model.create(
        "regions:\n- {shape: " + rectangle(0, 0, 10, 10) +
        ", terrain: {gamma_db: 0}, patch_spacing_m: 1}\n- {shape: " + rectangle(0, 20, 5, 30) +
        ", terrain: {gamma_db: 0}, patch_spacing_m: 1}\n");
    if (is_ok(status)) status = model.bind();
    log.expect(is_ok(status), "binds: " + model.message);
    MechanismCapacity capacity{};
    log.expect(is_ok(model.clutter->capacity(capacity)) && capacity.carriers == 150 &&
                   capacity.sub_batches == 1,
               format("capacity {%lld, %d} == {150, 1}",
                      static_cast<long long>(capacity.carriers),
                      capacity.sub_batches));
    log.expect(
        model.clutter->spec().max_patches == 100000 && model.clutter->spec().motion_phasors == 32,
        "defaults max_patches 100000 and motion_phasors 32");
    return log.result();
  }

  // ---------------------------------------------------------------- GPU checks

  Rows static_rows(std::array<double, 3> position,
                   std::size_t count,
                   double start_s,
                   double step_s) {
    Rows rows;
    for (std::size_t r = 0; r < count; ++r)
      rows.add(position, {0, 0, 0}, start_s + step_s * static_cast<double>(r));
    return rows;
  }

  int carrier_layout() {
    CheckLog log;
    const std::array<double, 3> anchor{1000.25, -2000.5, 3.0};
    Model model;
    model.scene = Scene(anchor);
    const std::string yaml =
        "regions:\n- {shape: {annulus: {center_m: [1000, -2000], range_m: [50, 80], azimuth_deg: "
        "[0, 90]}}, "
        "terrain: {gamma_db: -10}, patch_spacing_m: 2.5, seed: 4}\n- {shape: " +
        rectangle(900, -2100, 930, -2090) +
        ", terrain: {gamma_db: -12}, patch_spacing_m: 1.5, wind_mps: 3}\n";
    if (!is_ok(model.build(yaml))) {
      log.expect(false, "build: " + model.message);
      return log.result();
    }
    Rows rows;
    rows.add({1000, -2000, 40}, {1, 2, 0}, 0.0);
    rows.add({1001, -2000, 40}, {1, 2, 0}, 1e-3);
    rows.add({1002, -2000, 41}, {1, 2, 0}, 2e-3);
    const Carriers carriers = launch(*model.clutter, rows, anchor);
    const auto& patches = model.clutter->patches();
    const auto& regions = model.clutter->regions();
    bool entries = true, velocity = true;
    for (std::size_t r = 0; r < rows.size(); ++r)
      for (std::size_t p = 0; p < carriers.count; ++p) {
        const double spacing = regions[patches[p].region].spacing_m;
        const double center[3] = {(static_cast<double>(patches[p].i) + 0.5) * spacing,
                                  (static_cast<double>(patches[p].j) + 0.5) * spacing,
                                  0.0};
        for (int k = 0; k < 3; ++k) {
          entries = entries && same_bits(carriers.entry_pos[3 * (r * carriers.count + p) + k],
                                         (center[k] - anchor[k]));
          velocity = velocity && carriers.velocity[3 * (r * carriers.count + p) + k] == 0.0f;
        }
      }
    log.expect(carriers.count > 100, format("%zu carriers", carriers.count));
    log.expect(entries, "entry_pos == f64(center - anchor) bitwise, z == f64(-anchor_z)");
    log.expect(velocity, "velocity == 0");
    bool labels = true;
    for (std::size_t p = 0; p < carriers.count; ++p)
      labels = labels && carriers.instance_id[p] == -1 && carriers.class_id[p] == 0 &&
               carriers.bounce_order[p] == 1;
    log.expect(labels, "labels -1, 0, 1");
    bool anchor_ok = true;
    for (int k = 0; k < 3; ++k) anchor_ok = anchor_ok && same_bits(carriers.anchor[k], anchor[k]);
    log.expect(anchor_ok, "anchor copied bitwise");
    return log.result();
  }

  const std::string kDeterminismYaml =
      "regions:\n"
      "- {shape: {annulus: {center_m: [0, 0], range_m: [300, 420], azimuth_deg: [-20, 25]}}, "
      "terrain: {preset: forest_low_relief}, "
      "distribution: {family: k, shape: 0.7}, patch_spacing_m: 3, seed: 21}\n"
      "- {shape: " +
      rectangle(-400, 100, -250, 180) +
      ", terrain: {gamma_db: -14}, distribution: {family: weibull, shape: 1.6}, "
      "wind_mps: 5, patch_spacing_m: 2.5, seed: 22}\n"
      "- {shape: {polygon: [[100, -500], [260, -480], [180, -350]]}, terrain: {gamma_db: -18}, "
      "distribution: {family: lognormal, shape: 1.2}, wind_mps: 9, patch_spacing_m: 2, seed: 23}\n";

  Rows moving_rows(std::size_t count) {
    Rows rows;
    for (std::size_t r = 0; r < count; ++r) {
      const double t = 37.0 + 1.25e-3 * static_cast<double>(r);
      rows.add({-30.0 + 80.0 * (t - 37.0), 5.0, 120.0 + 0.5 * (t - 37.0)}, {80.0f, 0.0f, 0.5f}, t);
    }
    return rows;
  }

  int determinism() {
    CheckLog log;
    const std::array<double, 3> anchor{0, 0, 0};
    Model model;
    if (!is_ok(model.build(kDeterminismYaml))) {
      log.expect(false, "build: " + model.message);
      return log.result();
    }
    const Rows rows = moving_rows(64);
    const Carriers full = launch(*model.clutter, rows, anchor);
    const auto compare = [&](const Carriers& part, std::size_t first, const std::string& what) {
      bool equal = true;
      for (std::size_t r = 0; r < part.rows; ++r)
        for (std::size_t p = 0; p < part.count; ++p) {
          equal = equal && same_c64(part.at(r, p), full.at(first + r, p));
          for (int k = 0; k < 3; ++k)
            equal = equal && same_bits(part.entry_pos[3 * (r * part.count + p) + k],
                                       full.entry_pos[3 * ((first + r) * full.count + p) + k]);
        }
      log.expect(equal, what);
    };
    for (std::size_t r = 0; r < 64; ++r)
      compare(launch(*model.clutter, rows.subset(r, 1), anchor), r, format("single row %zu", r));
    compare(launch(*model.clutter, rows.subset(0, 7), anchor), 0, "rows [0, 7)");
    compare(launch(*model.clutter, rows.subset(7, 25), anchor), 7, "rows [7, 32)");
    compare(launch(*model.clutter, rows.subset(32, 32), anchor), 32, "rows [32, 64)");
    compare(launch(*model.clutter, rows.subset(0, 40), anchor),
            0,
            "rows [0, 40) (fill rows 24..39)");
    compare(launch(*model.clutter, rows.subset(24, 40), anchor),
            24,
            "rows [24, 64) (fill rows 24..39)");
    Model again;
    if (!is_ok(again.build(kDeterminismYaml))) {
      log.expect(false, "second build: " + again.message);
      return log.result();
    }
    compare(launch(*again.clutter, rows, anchor), 0, "a second model built from the same params");
    std::size_t nonzero = 0;
    for (const c64& value : full.amplitude) nonzero += norm2(value) > 0;
    std::printf("%zu carriers x 64 rows, %zu nonzero amplitudes\n", full.count, nonzero);
    log.expect(nonzero == full.amplitude.size(), "no carrier is culled in this geometry");
    return log.result();
  }

  int default_distribution() {
    CheckLog log;
    const std::string shape = rectangle(200, -50, 260, 50);
    Model implicit, explicit_k;
    if (!is_ok(implicit.build(config(shape, "{preset: urban}", "patch_spacing_m: 1, seed: 5"))) ||
        !is_ok(explicit_k.build(
            config(shape,
                   "{preset: urban}",
                   "patch_spacing_m: 1, seed: 5, distribution: {family: k, shape: 1}")))) {
      log.expect(false, "build: " + implicit.message + explicit_k.message);
      return log.result();
    }
    const Rows rows = static_rows({0, 0, 20}, 1, 0, 0);
    const Carriers a = launch(*implicit.clutter, rows, {0, 0, 0});
    const Carriers b = launch(*explicit_k.clutter, rows, {0, 0, 0});
    bool equal = a.amplitude.size() == b.amplitude.size();
    for (std::size_t k = 0; equal && k < a.amplitude.size(); ++k)
      equal = same_c64(a.amplitude[k], b.amplitude[k]);
    log.expect(
        equal,
        format("preset default distribution equals {family: k, shape: 1} bitwise (%zu carriers)",
               a.count));
    return log.result();
  }

  int sigma0_per_terrain() {
    CheckLog log;
    const double d = 34000.0 / 4096.0;
    const std::string shape = rectangle(100, 0, 34100, 16 * d);
    const std::string extra = format("patch_spacing_m: %.17g, seed: 9", d);
    const Rows rows = static_rows({0, 0, 300}, 1, 0, 0);
    const auto& presets = reference_presets();
    const auto evaluate = [&](double carrier_hz,
                              const std::string& terrain,
                              Carriers& out,
                              std::vector<double>& degrees) {
      Model model;
      model.timeline.description.carrier_hz = carrier_hz;
      if (!is_ok(model.build(config(shape, terrain, extra)))) {
        log.expect(false, terrain + ": " + model.message);
        return false;
      }
      out = launch(*model.clutter, rows, {0, 0, 0});
      degrees.resize(out.count);
      for (std::size_t p = 0; p < out.count; ++p) {
        const auto& patch = model.clutter->patches()[p];
        const double x = (patch.i + 0.5) * d, y = (patch.j + 0.5) * d;
        degrees[p] = std::atan2(300.0, std::hypot(x, y)) * (180.0 / std::numbers::pi);
      }
      return true;
    };
    const auto compare = [&](const std::string& what,
                             const Carriers& terrain,
                             const Carriers& zero,
                             const std::vector<double>& degrees,
                             const std::function<double(double)>& sigma) {
      double worst = 0;
      for (std::size_t p = 0; p < terrain.count; ++p) {
        const double measured = norm2(terrain.amplitude[p]) / norm2(zero.amplitude[p]);
        worst = std::max(worst, relative_error(measured, sigma(degrees[p]) / sin_deg(degrees[p])));
      }
      log.bound(what + " |a_T|^2/|a_0|^2 vs sigma0_T/sin(psi), relative", worst, 2e-6);
    };
    for (int band = 0; band < 5; ++band) {
      Carriers zero;
      std::vector<double> degrees;
      if (!evaluate(kNominalHz[band], kGammaZero, zero, degrees)) continue;
      if (band == 0) log.expect(zero.count == 65536, format("%zu patches", zero.count));
      for (const ReferencePreset& preset : presets) {
        Carriers terrain;
        std::vector<double> unused;
        if (!evaluate(kNominalHz[band], format("{preset: %s}", preset.name), terrain, unused))
          continue;
        compare(format("%s band %d", preset.name, band), terrain, zero, degrees, [&](double deg) {
          return reference_preset_sigma0(preset, band, deg);
        });
      }
    }
    Carriers zero, gamma, table;
    std::vector<double> degrees, unused;
    if (evaluate(9.2e9, kGammaZero, zero, degrees) &&
        evaluate(9.2e9, "{gamma_db: -12}", gamma, unused))
      compare("gamma_db -12", gamma, zero, degrees, [](double deg) {
        return std::pow(10.0, -1.2) * sin_deg(deg);
      });
    const std::vector<std::pair<double, double>> nodes{{0, -40},
                                                       {1, -30},
                                                       {3, -25},
                                                       {10, -20},
                                                       {30, -15},
                                                       {90, -10}};
    if (evaluate(9.2e9,
                 "{sigma0_table: {grazing_deg: [0, 1, 3, 10, 30, 90], sigma0_db: [-40, -30, -25, "
                 "-20, -15, -10]}}",
                 table,
                 unused))
      compare("6-node table", table, zero, degrees, [&](double deg) {
        return std::pow(10.0, 0.1 * interpolate_db(nodes, deg));
      });
    return log.result();
  }

  int mean_power() {
    CheckLog log;
    Model model;
    const std::string yaml =
        config(rectangle(100, -1024, 2148, 1024),
               kGammaZero,
               "patch_spacing_m: 1, seed: 31, distribution: {family: rayleigh}",
               1 << 23);
    if (!is_ok(model.build(yaml))) {
      log.expect(false, "build: " + model.message);
      return log.result();
    }
    const Carriers carriers = launch(*model.clutter, static_rows({0, 0, 50}, 1, 0, 0), {0, 0, 0});
    const std::size_t n = carriers.count;
    log.expect(n == (1u << 22), format("N = %zu", n));
    double sum = 0;
    for (std::size_t p = 0; p < n; ++p) {
      const auto& patch = model.clutter->patches()[p];
      const double x = patch.i + 0.5, y = patch.j + 0.5;
      const double sine = 50.0 / std::sqrt(x * x + y * y + 2500.0);
      sum += norm2(carriers.amplitude[p]) / sine;
    }
    const double mean = sum / static_cast<double>(n);
    std::printf("mean |a|^2 / (sin(psi) A) = %.6f\n", mean);
    log.bound("|q - 1|", std::abs(mean - 1.0), 5.0 / std::sqrt(static_cast<double>(n)));
    return log.result();
  }

  // ---------------------------------------------------------------- statistics

  double ks_distance(std::vector<double>& values, const std::function<double(double)>& cdf) {
    std::sort(values.begin(), values.end());
    const double n = static_cast<double>(values.size());
    double worst = 0;
    for (std::size_t k = 0; k < values.size(); ++k) {
      const double f = cdf(values[k]);
      worst = std::max({worst, f - static_cast<double>(k) / n, static_cast<double>(k + 1) / n - f});
    }
    return worst;
  }

  int distribution_fit() {
    CheckLog log;
    struct Case {
      std::string name, distribution;
      std::function<double(double)> cdf;
    };
    const auto k_cdf = [](double nu) {
      return [nu](double x) {
        if (x <= 0) return 0.0;
        const double z = 2.0 * std::sqrt(nu * x);
        return 1.0 - 2.0 / std::tgamma(nu) * std::pow(nu * x, nu / 2.0) * std::cyl_bessel_k(nu, z);
      };
    };
    const auto weibull_cdf = [](double shape) {
      const double lambda = 1.0 / std::sqrt(std::tgamma(1.0 + 2.0 / shape));
      return [shape, lambda](double x) {
        return 1.0 - std::exp(-std::pow(std::sqrt(x) / lambda, shape));
      };
    };
    const auto lognormal_cdf = [](double sigma) {
      return [sigma](double x) {
        return x <= 0 ? 0.0
                      : 0.5 * std::erfc(-(std::log(x) + 0.5 * sigma * sigma) /
                                        (sigma * std::sqrt(2.0)));
      };
    };
    const std::vector<Case> cases{
        {"rayleigh", "{family: rayleigh}", [](double x) { return 1.0 - std::exp(-x); }},
        {"k 0.5", "{family: k, shape: 0.5}", k_cdf(0.5)},
        {"k 1", "{family: k, shape: 1}", k_cdf(1.0)},
        {"k 4", "{family: k, shape: 4}", k_cdf(4.0)},
        {"weibull 0.8", "{family: weibull, shape: 0.8}", weibull_cdf(0.8)},
        {"weibull 2", "{family: weibull, shape: 2}", weibull_cdf(2.0)},
        {"weibull 3.5", "{family: weibull, shape: 3.5}", weibull_cdf(3.5)},
        {"lognormal 0.5", "{family: lognormal, shape: 0.5}", lognormal_cdf(0.5)},
        {"lognormal 2", "{family: lognormal, shape: 2}", lognormal_cdf(2.0)},
    };
    std::uint64_t seed = 101;
    for (const Case& c : cases) {
      Model model;
      const std::string yaml = config(rectangle(100, -512, 1124, 512),
                                      kUnitTable,
                                      format("patch_spacing_m: 1, seed: %llu, distribution: %s",
                                             static_cast<unsigned long long>(seed++),
                                             c.distribution.c_str()),
                                      1 << 21);
      if (!is_ok(model.build(yaml))) {
        log.expect(false, c.name + ": " + model.message);
        continue;
      }
      const Carriers carriers = launch(*model.clutter, static_rows({0, 0, 50}, 1, 0, 0), {0, 0, 0});
      const double n = static_cast<double>(carriers.count);
      std::vector<double> power(carriers.count), phase(carriers.count);
      double mean = 0;
      for (std::size_t p = 0; p < carriers.count; ++p) {
        const c64 a = carriers.amplitude[p];
        power[p] = norm2(a);
        mean += power[p];
        double turn = std::atan2(static_cast<double>(a.imag()), static_cast<double>(a.real())) /
                      (2 * std::numbers::pi);
        phase[p] = turn < 0 ? turn + 1.0 : turn;
      }
      std::printf("%s: N = %.0f, mean |s|^2 = %.5f\n", c.name.c_str(), n, mean / n);
      log.bound(c.name + " KS(|s|^2)", ks_distance(power, c.cdf), 2.30 / std::sqrt(n));
      log.bound(c.name + " KS(phase)",
                ks_distance(phase, [](double u) { return std::clamp(u, 0.0, 1.0); }),
                2.30 / std::sqrt(n));
    }
    return log.result();
  }

  // ---------------------------------------------------------------- internal motion

  struct MotionCase {
    std::string name;
    double wind_mps, carrier_hz, step_s;
  };

  const std::vector<MotionCase> kMotionCases{{"10 mph at 9.2 GHz", 4.4704, 9.2e9, 2.5e-3},
                                             {"5 mph at 1.23 GHz", 2.2352, 1.23e9, 25e-3}};
  constexpr std::size_t kMotionRows = 256, kMotionBatches = 64;

  // x_p(t_k) for 2^14 Rayleigh patches with sigma0 A = 1; [T, C].
  bool motion_series(const MotionCase& c,
                     Carriers& out,
                     curf::land_clutter::InternalMotion& motion) {
    Model model;
    model.timeline.description.carrier_hz = c.carrier_hz;
    const std::string yaml = config(
        rectangle(500, -64, 628, 64),
        kUnitTable,
        format("patch_spacing_m: 1, seed: 77, wind_mps: %.17g, distribution: {family: rayleigh}",
               c.wind_mps));
    if (!is_ok(model.build(yaml))) {
      std::printf("FAIL build: %s\n", model.message.c_str());
      return false;
    }
    motion = model.clutter->regions()[0].motion;
    out = launch(*model.clutter, static_rows({0, 0, 40}, kMotionRows, 100.0, c.step_s), {0, 0, 0});
    return out.count == 16384;
  }

  // Batch-means estimate of a ratio of sums: the overall ratio and its standard error.
  struct Ratio {
    double value, se;
  };
  Ratio batch_ratio(const std::vector<double>& numerator, const std::vector<double>& denominator) {
    const std::size_t patches = numerator.size(), size = patches / kMotionBatches;
    double total_n = 0, total_d = 0, sum = 0, sum2 = 0;
    for (std::size_t b = 0; b < kMotionBatches; ++b) {
      double n = 0, d = 0;
      for (std::size_t p = b * size; p < (b + 1) * size; ++p)
        n += numerator[p], d += denominator[p];
      total_n += n, total_d += d;
      sum += n / d, sum2 += (n / d) * (n / d);
    }
    const double batches = static_cast<double>(kMotionBatches);
    const double variance = (sum2 - sum * sum / batches) / (batches - 1);
    return {total_n / total_d, std::sqrt(std::max(0.0, variance) / batches)};
  }

  int motion_autocorrelation() {
    CheckLog log;
    const std::vector<std::size_t> lags{1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64, 128, 200};
    for (const MotionCase& c : kMotionCases) {
      Carriers x;
      curf::land_clutter::InternalMotion motion{};
      if (!motion_series(c, x, motion)) {
        log.expect(false, c.name + " series");
        continue;
      }
      const double lambda = curf::kSpeedOfLight / c.carrier_hz,
                   beta_f = motion.beta_s_per_m * lambda / 2.0;
      const double dc2 = motion.dc_amplitude * motion.dc_amplitude,
                   ac2 = motion.ac_amplitude * motion.ac_amplitude;
      std::printf("%s: r = %.6f, beta = %.6f s/m, DC fraction %.6f\n",
                  c.name.c_str(),
                  motion.dc_to_ac_ratio,
                  motion.beta_s_per_m,
                  dc2);
      for (const std::size_t lag : lags) {
        std::vector<double> re(x.count), im(x.count), den(x.count);
        for (std::size_t p = 0; p < x.count; ++p) {
          std::complex<double> product = 0;
          double power = 0;
          for (std::size_t t = 0; t + lag < kMotionRows; ++t) {
            const c64 a = x.at(t + lag, p), b = x.at(t, p);
            product += std::complex<double>(a.real(), a.imag()) *
                       std::conj(std::complex<double>(b.real(), b.imag()));
            power += 0.5 * (norm2(a) + norm2(b));
          }
          re[p] = product.real(), im[p] = product.imag(), den[p] = power;
        }
        const Ratio real = batch_ratio(re, den), imag = batch_ratio(im, den);
        const double tau = static_cast<double>(lag) * c.step_s;
        const double expected =
            dc2 + ac2 / (1.0 + std::pow(2.0 * std::numbers::pi * tau / beta_f, 2));
        std::printf("  lag %3zu: Re R = %.5f expected %.5f (se %.1e), Im R = %+.5f\n",
                    lag,
                    real.value,
                    expected,
                    real.se,
                    imag.value);
        log.bound(format("%s lag %zu |Re R - expected|", c.name.c_str(), lag),
                  std::abs(real.value - expected),
                  5 * real.se + 1e-4);
        log.bound(format("%s lag %zu |Im R|", c.name.c_str(), lag),
                  std::abs(imag.value),
                  5 * imag.se + 1e-4);
      }
    }
    return log.result();
  }

  int motion_spectrum() {
    CheckLog log;
    constexpr std::size_t T = kMotionRows;
    constexpr std::size_t grid = 1 << 16;
    const std::vector<std::pair<int, int>> bands{{0, 2},
                                                 {3, 5},
                                                 {6, 10},
                                                 {11, 20},
                                                 {21, 40},
                                                 {41, 128}};
    std::vector<double> window(T);
    for (std::size_t t = 0; t < T; ++t)
      window[t] = 0.5 * (1.0 - std::cos(2 * std::numbers::pi * t / T));
    // DFT twiddles e^{-i 2 pi k t / T}.
    std::vector<std::complex<double>> twiddle(T);
    for (std::size_t m = 0; m < T; ++m) twiddle[m] = std::polar(1.0, -2 * std::numbers::pi * m / T);
    for (const MotionCase& c : kMotionCases) {
      Carriers x;
      curf::land_clutter::InternalMotion motion{};
      if (!motion_series(c, x, motion)) {
        log.expect(false, c.name + " series");
        continue;
      }
      const double fs = 1.0 / c.step_s, lambda = curf::kSpeedOfLight / c.carrier_hz;
      const double beta_f = motion.beta_s_per_m * lambda / 2.0;
      const double dc2 = motion.dc_amplitude * motion.dc_amplitude,
                   ac2 = motion.ac_amplitude * motion.ac_amplitude;
      // H(nu) = |sum_t w_t e^{i 2 pi nu t dt}|^2 on a periodic grid of fs / 2^16.
      std::vector<double> response(grid);
      for (std::size_t n = 0; n < grid; ++n) {
        std::complex<double> sum = 0;
        for (std::size_t t = 0; t < T; ++t)
          sum +=
              window[t] * std::polar(1.0, 2 * std::numbers::pi * static_cast<double>(n) * t / grid);
        response[n] = std::norm(sum);
      }
      // Laplace(beta_f) mass per cell centered at f_n = (n - grid/2) fs / grid.
      const double cell = fs / grid;
      std::vector<double> mass(grid);
      const auto cdf = [&](double f) { return laplace_cdf(beta_f, f); };
      for (std::size_t n = 0; n < grid; ++n) {
        const double f = (static_cast<double>(n) - grid / 2.0) * cell;
        mass[n] = cdf(f + cell / 2) - cdf(f - cell / 2);
      }
      std::vector<double> expected(T);
      for (std::size_t k = 0; k < T; ++k) {
        const long bin = static_cast<long>(k) - static_cast<long>(T / 2);  // k - T/2 in [-T/2, T/2)
        const long shift = bin * static_cast<long>(grid / T);
        double ac = 0;
        for (std::size_t n = 0; n < grid; ++n) {
          const long offset =
              static_cast<long>(n) - static_cast<long>(grid / 2) - shift;  // f_n - f_k in cells
          ac += mass[n] * response[static_cast<std::size_t>(
                              ((offset % static_cast<long>(grid)) + grid) % grid)];
        }
        const std::size_t dc_index =
            static_cast<std::size_t>(((-shift % static_cast<long>(grid)) + grid) % grid);
        expected[k] = dc2 * response[dc_index] + ac2 * ac;
      }
      double expected_total = 0;
      for (const double value : expected) expected_total += value;

      // Per-patch periodogram band powers.
      std::vector<std::vector<double>> band_power(bands.size(), std::vector<double>(x.count));
      std::vector<double> total(x.count);
      for (std::size_t p = 0; p < x.count; ++p) {
        std::vector<std::complex<double>> series(T);
        for (std::size_t t = 0; t < T; ++t) {
          const c64 a = x.at(t, p);
          series[t] = window[t] * std::complex<double>(a.real(), a.imag());
        }
        for (std::size_t k = 0; k < T; ++k) {
          const std::size_t bin = (k + T / 2) % T;  // index k holds frequency k - T/2
          std::complex<double> sum = 0;
          for (std::size_t t = 0; t < T; ++t) sum += series[t] * twiddle[(bin * t) % T];
          const double power = std::norm(sum);
          total[p] += power;
          const int frequency = std::abs(static_cast<int>(k) - static_cast<int>(T / 2));
          for (std::size_t b = 0; b < bands.size(); ++b)
            if (frequency >= bands[b].first && frequency <= bands[b].second)
              band_power[b][p] += power;
        }
      }
      for (std::size_t b = 0; b < bands.size(); ++b) {
        double expected_band = 0;
        for (std::size_t k = 0; k < T; ++k) {
          const int frequency = std::abs(static_cast<int>(k) - static_cast<int>(T / 2));
          if (frequency >= bands[b].first && frequency <= bands[b].second)
            expected_band += expected[k];
        }
        const double fraction = expected_band / expected_total;
        const Ratio measured = batch_ratio(band_power[b], total);
        std::printf("  %s band |k| %d-%d: %.5f expected %.5f (se %.1e)\n",
                    c.name.c_str(),
                    bands[b].first,
                    bands[b].second,
                    measured.value,
                    fraction,
                    measured.se);
        log.bound(
            format("%s band %d-%d fraction error", c.name.c_str(), bands[b].first, bands[b].second),
            std::abs(measured.value - fraction),
            5 * measured.se + 2e-4);
      }
    }
    return log.result();
  }

  int motion_off() {
    CheckLog log;
    Model model;
    if (!is_ok(model.build(
            config(rectangle(100, -10, 140, 10), kGammaZero, "patch_spacing_m: 1, seed: 8")))) {
      log.expect(false, "build: " + model.message);
      return log.result();
    }
    const Carriers x = launch(*model.clutter, static_rows({0, 0, 30}, 16, 3.0, 0.01), {0, 0, 0});
    bool equal = true;
    for (std::size_t r = 1; r < x.rows; ++r)
      for (std::size_t p = 0; p < x.count; ++p) equal = equal && same_c64(x.at(r, p), x.at(0, p));
    log.expect(equal, format("wind 0: every row equals row 0 bitwise (%zu carriers)", x.count));
    return log.result();
  }

  int receive_span() {
    CheckLog log;
    struct Case {
      std::string name;
      Domain domain;
      double axis0, step, lookback;
      std::int32_t samples;
      double support_end;
    };
    const std::vector<Case> cases{
        {"PD, no history", Domain::fast_time, 1e-6, 1e-8, 0, 200, 1e-6},
        {"PD, lookback 20 us", Domain::fast_time, 1e-6, 1e-8, 20e-6, 200, 1e-6},
        {"dechirped", Domain::dechirped, 5e-6, 5e-8, 0, 256, 40e-6}};
    for (const Case& c : cases) {
      Model model;
      model.timeline.description.domain = c.domain;
      model.timeline.description.axis0 = c.axis0;
      model.timeline.description.axis_step = c.step;
      model.timeline.description.sample_count = c.samples;
      model.timeline.description.lookback_s = c.lookback;
      model.waveform.forms = {FakeWaveform::rectangular(c.support_end, 1e8)};
      if (!is_ok(model.build(config(rectangle(10, -0.25, 9010, 0.25),
                                    "{gamma_db: -10}",
                                    "patch_spacing_m: 0.5, seed: 12",
                                    1 << 20)))) {
        log.expect(false, c.name + ": " + model.message);
        continue;
      }
      Rows rows;
      rows.add({0, 0, 30}, {150, 0, 0}, 0.0);
      const Carriers x = launch(*model.clutter, rows, {0, 0, 0});
      // PD history ends the span where the echo still ends within the look-back, less the
      // margin.
      const bool look_back = c.domain == Domain::fast_time && c.lookback > 0;
      const double gate_end = c.axis0 + (c.samples - 1) * c.step;
      const double upper = look_back ? c.lookback + c.axis0 - c.support_end : c.lookback + gate_end;
      const double lower = c.axis0 - c.support_end;
      const double margin =
          2 * c.step + (150.0 * (c.lookback + gate_end + c.step) + 10.0) / curf::kSpeedOfLight;
      std::size_t inside = 0, outside = 0, wrong = 0, near_edge = 0;
      for (std::size_t p = 0; p < x.count; ++p) {
        const auto& patch = model.clutter->patches()[p];
        const double dx = (patch.i + 0.5) * 0.5, dy = (patch.j + 0.5) * 0.5, dz = -30.0;
        const double ground = std::hypot(dx, dy);
        const double tau = 2.0 * std::sqrt(ground * ground + dz * dz) / curf::kSpeedOfLight;
        const double lo = lower - margin, hi = look_back ? upper - margin : upper + margin;
        if (std::abs(tau - lo) < 1e-12 || std::abs(tau - hi) < 1e-12) {
          ++near_edge;
          continue;
        }
        const bool in = tau >= lo && tau <= hi;
        const c64 a = x.amplitude[p];
        const bool zero = a.real() == 0.0f && a.imag() == 0.0f;
        (in ? inside : outside) += 1;
        wrong += in == zero;
      }
      std::printf("%s: %zu inside, %zu outside, %zu wrong, %zu within 1e-12 s of an edge\n",
                  c.name.c_str(),
                  inside,
                  outside,
                  wrong,
                  near_edge);
      log.expect(inside > 0 && outside > 0 && wrong == 0 && near_edge == 0, c.name);
    }
    return log.result();
  }

  // K and Rayleigh keep their family at a fixed time with wind on (10 mph, X band). KS of
  // |a|^2 / (sigma0 A) across patches at one time with M = 1024 phasors (so g is Gaussian to
  // 1e-4 in E|g|^4), and the normalized fourth moment at the default M = 32 against its exact
  // value (1 + 1/nu)(2 - ac^4 / M).
  int distribution_with_wind() {
    CheckLog log;
    struct Case {
      std::string name, distribution;
      double nu;  // 0: Rayleigh
      int phasors;
    };
    const std::vector<Case> cases{{"rayleigh, M = 1024", "{family: rayleigh}", 0, 1024},
                                  {"k 1, M = 1024", "{family: k, shape: 1}", 1, 1024},
                                  {"rayleigh, M = 32", "{family: rayleigh}", 0, 32},
                                  {"k 1, M = 32", "{family: k, shape: 1}", 1, 32}};
    std::uint64_t seed = 401;
    for (const Case& c : cases) {
      Model model;
      const std::string yaml =
          format("motion_phasors: %d\n", c.phasors) +
          config(rectangle(100, -512, 1124, 512),
                 kUnitTable,
                 format("patch_spacing_m: 1, seed: %llu, wind_mps: 4.4704, distribution: %s",
                        static_cast<unsigned long long>(seed++),
                        c.distribution.c_str()),
                 1 << 21);
      if (!is_ok(model.build(yaml))) {
        log.expect(false, c.name + ": " + model.message);
        continue;
      }
      const auto motion = model.clutter->regions()[0].motion;
      const Carriers x = launch(*model.clutter, static_rows({0, 0, 50}, 1, 137.25, 0), {0, 0, 0});
      const std::size_t n = x.count;
      std::vector<double> power(n);
      for (std::size_t p = 0; p < n; ++p) power[p] = norm2(x.amplitude[p]);
      const double ac4 = std::pow(motion.ac_amplitude, 4);
      const double texture4 = c.nu > 0 ? 1.0 + 1.0 / c.nu : 1.0;
      const double expected = texture4 * (2.0 - ac4 / c.phasors);
      // Batch means of the ratio E|a|^4 / (E|a|^2)^2.
      constexpr std::size_t batches = 64;
      const std::size_t size = n / batches;
      double total2 = 0, total4 = 0, sum = 0, sum_squares = 0;
      for (std::size_t b = 0; b < batches; ++b) {
        double m2 = 0, m4 = 0;
        for (std::size_t p = b * size; p < (b + 1) * size; ++p)
          m2 += power[p], m4 += power[p] * power[p];
        total2 += m2, total4 += m4;
        const double ratio = (m4 / size) / ((m2 / size) * (m2 / size));
        sum += ratio, sum_squares += ratio * ratio;
      }
      const double moment = (total4 / n) / ((total2 / n) * (total2 / n));
      const double se =
          std::sqrt(std::max(0.0, (sum_squares - sum * sum / batches) / (batches - 1)) / batches);
      std::printf("%s: r = %.4f, E|a|^4/(E|a|^2)^2 = %.4f, expected %.4f (se %.1e)\n",
                  c.name.c_str(),
                  motion.dc_to_ac_ratio,
                  moment,
                  expected,
                  se);
      log.bound(c.name + " |fourth moment - expected|", std::abs(moment - expected), 5 * se);
      if (c.phasors == 1024) {
        const double nu = c.nu;
        const auto cdf =
            nu > 0 ? std::function<double(double)>([nu](double v) {
              if (v <= 0) return 0.0;
              return 1.0 - 2.0 / std::tgamma(nu) * std::pow(nu * v, nu / 2.0) *
                               std::cyl_bessel_k(nu, 2.0 * std::sqrt(nu * v));
            })
                   : std::function<double(double)>([](double v) { return 1.0 - std::exp(-v); });
        log.bound(c.name + " KS(|a|^2) at a fixed time",
                  ks_distance(power, cdf),
                  2.30 / std::sqrt(static_cast<double>(n)));
      }
    }
    return log.result();
  }

  // The per-block bounds against a brute force
  // over the patch centers: the maximum exactly, the minimum as a lower bound.
  int block_bounds() {
    CheckLog log;
    const std::vector<std::string> shapes{
        "{annulus: {center_m: [0, 0], range_m: [300, 900], azimuth_deg: [-40, 220]}}",
        "{annulus: {center_m: [50, -20], range_m: [0, 400]}}",
        "{polygon: [[0, 0], [400, 0], [400, 100], [100, 100], [100, 300], [0, 300]]}"};
    const std::vector<std::array<double, 4>> boxes{{-10, 10, -10, 10},
                                                   {-2000, -1500, 300, 320},
                                                   {150, 160, 150, 160},
                                                   {5000, 5100, 4000, 4000},
                                                   {-300, 300, -300, 300}};
    double worst_max = 0;
    int below = 0, checked = 0;
    for (const std::string& shape : shapes) {
      Model model;
      if (!is_ok(model.build(config(shape, kGammaZero, "patch_spacing_m: 7.5")))) {
        log.expect(false, shape + ": " + model.message);
        continue;
      }
      const auto& bounds = model.clutter->bounds()[0];
      for (const auto& box : boxes) {
        double nearest = 0, farthest = 0;
        curf::land_clutter::box_distance_bounds(bounds,
                                                box[0],
                                                box[1],
                                                box[2],
                                                box[3],
                                                nearest,
                                                farthest);
        double true_min = 1e300, true_max = 0;
        for (const auto& patch : model.clutter->patches()) {
          const double x = (patch.i + 0.5) * 7.5, y = (patch.j + 0.5) * 7.5;
          const double dx = std::max({box[0] - x, 0.0, x - box[1]}),
                       dy = std::max({box[2] - y, 0.0, y - box[3]});
          true_min = std::min(true_min, std::hypot(dx, dy));
          true_max = std::max(true_max,
                              std::hypot(std::max(std::abs(x - box[0]), std::abs(x - box[1])),
                                         std::max(std::abs(y - box[2]), std::abs(y - box[3]))));
        }
        worst_max = std::max(worst_max, std::abs(farthest - true_max) / true_max);
        below += nearest <= true_min * (1 + 1e-12) + 1e-9;
        ++checked;
        std::printf("box [%g, %g] x [%g, %g]: min bound %.3f <= %.3f, max %.3f = %.3f\n",
                    box[0],
                    box[1],
                    box[2],
                    box[3],
                    nearest,
                    true_min,
                    farthest,
                    true_max);
      }
    }
    log.expect(below == checked,
               format("minimum is a lower bound in %d of %d cases", below, checked));
    log.bound("maximum vs brute force, relative", worst_max, 1e-12);
    return log.result();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"grid_counts", grid_counts},
      {"auto_spacing", auto_spacing},
      {"refusals", refusals},
      {"contract_info", contract_info},
      {"carrier_layout", carrier_layout},
      {"determinism", determinism},
      {"default_distribution", default_distribution},
      {"sigma0_per_terrain", sigma0_per_terrain},
      {"mean_power", mean_power},
      {"distribution_fit", distribution_fit},
      {"motion_autocorrelation", motion_autocorrelation},
      {"motion_spectrum", motion_spectrum},
      {"motion_off", motion_off},
      {"receive_span", receive_span},
      {"distribution_with_wind", distribution_with_wind},
      {"block_bounds", block_bounds},
  };
  const auto found = checks.find(check);
  if (found == checks.end()) {
    std::fprintf(stderr, "usage: curf_land_clutter_mechanism_test <check>\n");
    return 2;
  }
  return found->second();
}
