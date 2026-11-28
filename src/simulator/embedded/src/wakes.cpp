// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The vessel wakes in the typed configuration: their check and owned copy, their scenario
 * section (the params of curf.wake.vessels and the vessels by mesh), the typed field of a
 * wake model's refusal, and the wake's registration.
 *
 * The value rules are the wake model's own: the typed check writes the model params and reads
 * them with curf::wake::read_wake_parameters, as the model's factory does when the pipeline
 * is configured, so no range is restated here; only what the params cannot carry (a number that
 * is not finite, a kind that is not an enumerator, an index) and the vessels' links to the
 * meshes are checked first, and the film's prepare-time rule on film_yield_mol_m2. A model's
 * message names its key ("curf.wake.vessels max_age_s must be ..."), which wake_field turns
 * into the typed field. The reading touches no GPU.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <curf/simulator/config/params.hpp>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "internal.hpp"
#include "model/wake_parameters.hpp"
#include "model/wake_registration.hpp"

namespace curf::simulator_detail {
  namespace {
    void refuse(config::Error& error, const std::string& path, const std::string& message) {
      std::snprintf(error.path, sizeof(error.path), "%s", path.c_str());
      std::snprintf(error.message, sizeof(error.message), "%s", message.c_str());
    }

    std::string vessel_path(std::size_t index) {
      return "wakes.vessels[" + std::to_string(index) + "]";
    }

    template <class T>
    void set_if(ParamTree& tree, std::string_view key, const std::optional<T>& value) {
      if (value) tree.set(key, *value);
    }
    void set_if(ParamTree& tree, std::string_view key, const std::optional<std::int32_t>& value) {
      if (value) tree.set(key, static_cast<std::int64_t>(*value));
    }

    // A vessel's overrides, by their model key, in the model's order.
    std::array<std::pair<const char*, const std::optional<double>*>, 12> overrides(
        const WakeVessel& v) {
      return {{{"initial_width_m", &v.initial_width_m},
               {"diffusivity_m2_s", &v.diffusivity_m2_s},
               {"entrainment_m_s", &v.entrainment_m_s},
               {"film_source_mol_m", &v.film_source_mol_m},
               {"film_yield_mol_m2", &v.film_yield_mol_m2},
               {"film_lifetime_s", &v.film_lifetime_s},
               {"bubble_source_m", &v.bubble_source_m},
               {"bubble_lifetime_s", &v.bubble_lifetime_s},
               {"foam_coverage", &v.foam_coverage},
               {"foam_width_m", &v.foam_width_m},
               {"foam_lifetime_s", &v.foam_lifetime_s},
               {"kelvin_amplitude_scale", &v.kelvin_amplitude_scale}}};
    }

    // The wake's own keys (everything but `vessels`), as the scenario section and the model
    // params write them.
    ParamTree wake_keys(const Wakes& w) {
      ParamTree tree = ParamTree::object();
      const WakeComponents& on = w.components;
      if (!(on.kelvin && on.film && on.bubbles && on.foam)) {
        ParamTree components = ParamTree::object();
        components.set("kelvin", on.kelvin);
        components.set("film", on.film);
        components.set("bubbles", on.bubbles);
        components.set("foam", on.foam);
        tree.set("components", std::move(components));
      }
      set_if(tree, "max_age_s", w.max_age_s);
      set_if(tree, "fade_threshold_db", w.fade_threshold_db);
      if (w.evaluation)
        tree.set("evaluation", *w.evaluation == WakeEvaluation::frozen ? "frozen" : "per_pulse");
      if (w.frozen_epoch) tree.set("frozen_epoch_gps_ns", w.frozen_epoch->gps_ns);
      set_if(tree, "kelvin_k_max_rad_m", w.kelvin_k_max_rad_m);
      set_if(tree, "kelvin_history_s", w.kelvin_history_s);
      ParamTree refinement = ParamTree::object();
      set_if(refinement, "x", w.kelvin_refinement.x);
      set_if(refinement, "z", w.kelvin_refinement.z);
      set_if(refinement, "t", w.kelvin_refinement.t);
      if (refinement.size()) tree.set("kelvin_refinement", std::move(refinement));
      return tree;
    }

    // One vessel's overrides that are set, after `first` (its scenario mesh or its mesh_id).
    ParamTree vessel_entry(const WakeVessel& vessel, std::string_view key, ParamTree first) {
      ParamTree entry = ParamTree::object();
      entry.set(key, std::move(first));
      for (const auto& [name, value] : overrides(vessel)) set_if(entry, name, *value);
      return entry;
    }

    // The checks the params cannot carry: finite numbers, enumerators, and the vessels' meshes
    // (an index, each mesh once, distinct mesh ids). The first refusal's path, or empty.
    std::string unreadable(const SimulatorConfig& in,
                           const std::vector<std::int64_t>& mesh_ids,
                           const char*& message) {
      // NOLINTNEXTLINE(bugprone-unchecked-optional-access): called only with wakes
      const Wakes& w = *in.wakes;
      message = "must be finite";
      const auto finite = [](const std::optional<double>& value) {
        return !value || std::isfinite(*value);
      };
      for (const auto& [value, key] : {std::pair{&w.max_age_s, "max_age_s"},
                                       std::pair{&w.fade_threshold_db, "fade_threshold_db"},
                                       std::pair{&w.kelvin_k_max_rad_m, "kelvin_k_max_rad_m"},
                                       std::pair{&w.kelvin_history_s, "kelvin_history_s"}})
        if (!finite(*value)) return std::string("wakes.") + key;
      message = "is not an enumerator";
      if (w.evaluation && *w.evaluation > WakeEvaluation::frozen) return "wakes.evaluation";
      for (std::size_t j = 0; j < w.vessels.size(); ++j) {
        const WakeVessel& vessel = w.vessels[j];
        message = "must be finite";
        for (const auto& [name, value] : overrides(vessel))
          if (!finite(*value)) return vessel_path(j) + "." + name;
        message = "indexes no mesh of SimulatorConfig::meshes";
        if (vessel.mesh >= in.meshes.size()) return vessel_path(j) + ".mesh";
        for (std::size_t k = 0; k < j; ++k) {
          message = "names a vessel mesh twice";
          if (w.vessels[k].mesh == vessel.mesh) return vessel_path(j) + ".mesh";
          message =
              "names a mesh whose MeshSource::id another vessel's mesh has: the wake tells its "
              "vessels apart by mesh id";
          if (mesh_ids[k] == mesh_ids[j]) return vessel_path(j) + ".mesh";
        }
      }
      return {};
    }

    // The first space-separated word of `text`; `text` keeps what follows it.
    std::string_view next_word(std::string_view& text) {
      const std::size_t end = text.find(' ');
      const std::string_view first = text.substr(0, end);
      text = end == std::string_view::npos ? std::string_view() : text.substr(end + 1);
      return first;
    }

    constexpr std::array<std::string_view, 9> kWakeKeys{"components",
                                                        "max_age_s",
                                                        "fade_threshold_db",
                                                        "evaluation",
                                                        "frozen_epoch_gps_ns",
                                                        "kelvin_k_max_rad_m",
                                                        "kelvin_history_s",
                                                        "kelvin_refinement",
                                                        "vessels"};

    // The model's reading of `params`; the message of its refusal, or empty.
    std::string model_refusal(const ParamTree& params) {
      try {
        (void)wake::read_wake_parameters(params.view());
      } catch (const ParamError& refusal) {
        return refusal.message ? refusal.message : "refused";
      }
      return {};
    }
  }  // namespace

  std::string wake_field(std::string_view message, std::string_view fallback) {
    std::string_view rest = message;
    if (next_word(rest) != "curf.wake.vessels") return std::string(fallback);
    const std::string_view key = next_word(rest);
    if (key == "frozen_epoch_gps_ns") return "wakes.frozen_epoch";
    if (std::find(kWakeKeys.begin(), kWakeKeys.end(), key) != kWakeKeys.end())
      return "wakes." + std::string(key);
    return std::string(fallback);
  }

  ParamTree wakes_section(const WakesData& wakes) {
    ParamTree section = wake_keys(wakes.value);
    ParamTree vessels = ParamTree::list();
    for (const WakeVessel& vessel : wakes.vessels)
      vessels.push(vessel_entry(vessel, "mesh", ParamTree("m" + std::to_string(vessel.mesh))));
    section.set("vessels", std::move(vessels));
    return section;
  }

  Status own_wakes(const SimulatorConfig& in, ConfigData& config, config::Error& error) noexcept {
    try {
      if (!in.wakes) return success();
      if (!in.sea) {
        refuse(error,
               "wakes",
               "wakes need the sea (SimulatorConfig::sea): the wake is a layer over the sea");
        return invalid("a Simulator input is outside its range");
      }
      const Wakes& w = *in.wakes;
      WakesData data;
      data.value = w;
      data.value.vessels = {};
      data.vessels.assign(w.vessels.begin(), w.vessels.end());
      for (const WakeVessel& vessel : w.vessels)
        data.mesh_ids.push_back(vessel.mesh < in.meshes.size()
                                    ? in.meshes[vessel.mesh].mesh.id.value_or(0)
                                    : std::int64_t{0});
      const char* message = "";
      const std::string path = unreadable(in, data.mesh_ids, message);
      if (!path.empty()) {
        refuse(error, path, message);
        return invalid("a Simulator input is outside its range");
      }
      // The model's reading: the wake's keys alone, then each vessel's overrides alone, so a
      // vessel's refusal names that vessel.
      ParamTree params = wake_keys(data.value);
      params.set("vessels", ParamTree::list());
      std::string refusal = model_refusal(params);
      if (!refusal.empty()) {
        refuse(error, wake_field(refusal, "wakes"), refusal);
        return invalid("a Simulator input is outside its range");
      }
      for (std::size_t j = 0; j < data.vessels.size(); ++j) {
        ParamTree one = ParamTree::object();
        one.set("vessels",
                ParamTree::list(
                    {vessel_entry(data.vessels[j], "mesh_id", ParamTree(data.mesh_ids[j]))}));
        refusal = model_refusal(one);
        if (refusal.empty()) continue;
        // "curf.wake.vessels vessels <key> must ...": the vessel's field.
        std::string_view rest = refusal;
        next_word(rest);
        next_word(rest);
        const std::string_view key = next_word(rest);
        std::string field = vessel_path(j);
        for (const auto& [name, value] : overrides(data.vessels[j]))
          if (key == name) field += "." + std::string(name);
        refuse(error, field, refusal);
        return invalid("a Simulator input is outside its range");
      }
      // The film's prepare-time rule: a vessel that sets film_yield_mol_m2 needs bubble_source_m
      // while one of the film, bubble and foam components is on.
      const WakeComponents& on = data.value.components;
      if (on.film || on.bubbles || on.foam)
        for (std::size_t j = 0; j < data.vessels.size(); ++j)
          if (data.vessels[j].film_yield_mol_m2 && !data.vessels[j].bubble_source_m) {
            refuse(error,
                   vessel_path(j) + ".film_yield_mol_m2",
                   "needs bubble_source_m: the film the rising bubbles add is film_yield_mol_m2 "
                   "times bubble_source_m");
            return invalid("a Simulator input is outside its range");
          }
      config.wakes = std::move(data);
      return success();
    } catch (const std::bad_alloc&) {
      refuse(error, "", "out of memory");
      return failure(StatusCode::out_of_memory, "the Simulator is out of memory");
    } catch (...) {
      refuse(error, "", "unexpected failure");
      return failure(StatusCode::internal, "unexpected Simulator failure");
    }
  }

  Status register_wakes(Registry& registry) noexcept { return wake::register_wake_model(registry); }
}  // namespace curf::simulator_detail
