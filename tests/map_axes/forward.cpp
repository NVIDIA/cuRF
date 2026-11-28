// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Stages that keep the map bins forward their input's MapAxes unchanged.
 *
 * Creates curf.dsp_cfar.cfar and curf.dsp_mti.mti from their registrations and
 * asks each for its output capacity with full, range-only and absent input
 * axes. The output must carry the input's axes pointer (the composer copies
 * the values), or none when the input has none. Host-only composition calls.
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <curf/contracts/validation.hpp>
#include <curf/simulator/runtime/capacity.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <string>

#include "cfar_stage.hpp"
#include "mti_stage.hpp"

namespace {
  using namespace curf;

  int failures = 0;

  void check(bool condition, const std::string& what) {
    if (condition) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
  }

  bool same_bits(const MapAxes& left, const MapAxes& right) {
    return !std::memcmp(&left, &right, sizeof(MapAxes));
  }

  // Ask one stage type for its output capacity with `axes` on its input.
  void check_forward(const Registry& registry,
                     const char* type,
                     const char* params_yaml,
                     std::size_t input_offset,
                     const MapAxes* axes,
                     const std::string& what) {
    RegisteredType entry{};
    if (!is_ok(registry.find(type, entry)) || !entry.stage) {
      check(false, what + ": " + type + " is registered");
      return;
    }
    config::Document* document = nullptr;
    config::Error error{};
    const std::string source = params_yaml;
    if (!is_ok(
            config::parse_yaml(*entry.schema, {source.data(), source.size()}, document, error))) {
      check(false, what + ": params parse (" + error.message + ")");
      return;
    }
    const Params& params = config::params(*document);
    StageObject stage{};
    if (!is_ok(registry.create_stage(type, params, stage))) {
      check(false, what + ": " + type + " is created");
      config::destroy_document(document);
      return;
    }

    FieldCapacity input_field{input_offset, {DType::c64, Device::cuda, 3, {1, 8, 64}}};
    const PortCapacity input{true, &input_field, 1, nullptr, axes};
    const CapacityQuery query{&params, {}, 8, &input, 1};
    PortCapacity output{};
    auto* deriving = dynamic_cast<IStageCapacity*>(stage.object);
    check(deriving && is_ok(deriving->output_capacities(query, &output, 1)),
          what + ": output capacity is derived");
    check(output.axes == axes, what + ": output carries the input axes pointer");
    if (axes && output.axes) check(same_bits(*output.axes, *axes), what + ": axes are unchanged");

    destroy_stage(stage);
    config::destroy_document(document);
  }
}  // namespace

int main() {
  Registry registry;
  check(is_ok(dsp::register_cfar_types(registry)), "CFAR registers");
  check(is_ok(dsp::register_types(registry)), "MTI registers");

  const MapAxes
      full{1.25, 3.1228381041666666, 2500.0, -4.865078438786589, 4, LinkGeometry::monostatic, {}};
  const MapAxes range_only = MapAxes::range_only(-0.5, 1.4989622900000001);
  // Bistatic axes (range sum, range-rate sum): a stage that rebuilt MapAxes and dropped the
  // geometry would change their bits.
  const MapAxes
      bistatic{2.5, 6.2456762083333332, 2500.0, -9.730156877573178, 4, LinkGeometry::bistatic, {}};
  const MapAxes bistatic_range =
      MapAxes::range_only(-1.0, 2.9979245800000001, LinkGeometry::bistatic);
  check(bistatic_range.geometry == LinkGeometry::bistatic && !bistatic_range.has_doppler(),
        "range_only keeps the geometry");
  check(full.has_doppler() && !range_only.has_doppler(), "has_doppler tells the states apart");
  check(range_only.doppler_zero_bin == -1 && std::isnan(range_only.doppler_bin_spacing_hz) &&
            std::isnan(range_only.velocity_bin_spacing_mps),
        "range_only marks the Doppler axis absent");

  const char* cfar_params =
      "{doppler_train: 1, doppler_guard: 0, range_train: 2, range_guard: 1, "
      "fa_prob: 0.001}";
  const std::size_t map = offsetof(DetectionMapBlock, rdmap);
  check_forward(registry, "curf.dsp_cfar.cfar", cfar_params, map, &full, "CFAR range-Doppler axes");
  check_forward(registry, "curf.dsp_cfar.cfar", cfar_params, map, &range_only, "CFAR range axis");
  check_forward(registry, "curf.dsp_cfar.cfar", cfar_params, map, nullptr, "CFAR without axes");
  check_forward(registry, "curf.dsp_cfar.cfar", cfar_params, map, &bistatic, "CFAR bistatic axes");
  check_forward(registry,
                "curf.dsp_cfar.cfar",
                cfar_params,
                map,
                &bistatic_range,
                "CFAR bistatic range axis");

  const std::size_t array = offsetof(PulseArrayBlock, data);
  check_forward(registry, "curf.dsp_mti.mti", "{}", array, &range_only, "MTI range axis");
  check_forward(registry, "curf.dsp_mti.mti", "{}", array, nullptr, "MTI without axes");
  check_forward(registry,
                "curf.dsp_mti.mti",
                "{}",
                array,
                &bistatic_range,
                "MTI bistatic range axis");

  if (failures) return 1;
  std::printf("map axes forwarding checks passed\n");
  return 0;
}
