// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The sea in the typed configuration: its check and owned copy, its scenario section
 * (the params of curf.ocean_surface.sea and curf.sea_clutter.ocean), and the rules the sea
 * adds between parts.
 *
 * The value rules are the sea models' own: the typed check writes the model params and runs the
 * models' factories on the host (the surface reads its params, resolves its sea state and plans
 * its FFT cascade; the clutter reads its params and lays out its patches), as the composer does
 * when it configures the pipeline, so no range is restated here; only what the params cannot
 * carry (a number that is not finite, an epoch below 0) is checked first, and the clutter's
 * prepare-time rule on the sea's wind. A model's message names its key ("ocean surface
 * region.extent_m must be ...", "sea clutter patch_spacing_m must be ..."), which sea_field
 * turns into the typed field. Neither factory touches the GPU.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <curf/simulator/config/params.hpp>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <string_view>

#include "internal.hpp"
#include "mechanism/ocean_mechanism.hpp"
#include "model/sea_model.hpp"

namespace curf::simulator_detail {
  namespace {
    // The clutter's frequency band and its tolerance on the transmit carrier
    // (ocean_mechanism.cpp), and its default block (ocean_mechanism.hpp).
    constexpr double kLowestFrequency_hz = 4e9, kHighestFrequency_hz = 12e9;
    constexpr double kCarrierTolerance = 0.01;
    constexpr std::int64_t kSeaDefaultBlock = 16;

    ParamTree pair(const std::array<double, 2>& value) {
      return ParamTree::list({value[0], value[1]});
    }

    template <class T>
    void set_if(ParamTree& tree, std::string_view key, const std::optional<T>& value) {
      if (value) tree.set(key, *value);
    }
    void set_if(ParamTree& tree, std::string_view key, const std::optional<std::int32_t>& value) {
      if (value) tree.set(key, static_cast<std::int64_t>(*value));
    }
    void set_if(ParamTree& tree,
                std::string_view key,
                const std::optional<std::array<double, 2>>& value) {
      if (value) tree.set(key, pair(*value));
    }

    // `sea.surface` as the surface model's params, without its epoch.
    ParamTree surface_tree(const SeaData& data) {
      const OceanSurface& s = data.value.surface;
      ParamTree tree = ParamTree::object();
      set_if(tree, "seed", s.seed);
      set_if(tree, "sea_state", s.sea_state);
      set_if(tree, "direction_deg", s.direction_deg);
      set_if(tree, "current_mps", s.current_mps);
      set_if(tree, "choppiness", s.choppiness);
      set_if(tree, "mean_level_m", s.mean_level_m);
      ParamTree overrides = ParamTree::object();
      set_if(overrides, "hs_m", s.overrides.hs_m);
      set_if(overrides, "tp_s", s.overrides.tp_s);
      set_if(overrides, "gamma", s.overrides.gamma);
      set_if(overrides, "spreading_s_max", s.overrides.spreading_s_max);
      set_if(overrides, "wind_speed_mps", s.overrides.wind_speed_mps);
      if (overrides.size()) tree.set("overrides", std::move(overrides));
      ParamTree region = ParamTree::object();
      set_if(region, "center_m", s.region.center_m);
      set_if(region, "extent_m", s.region.extent_m);
      set_if(region, "spacing_m", s.region.spacing_m);
      if (region.size()) tree.set("region", std::move(region));
      if (!data.cascade.empty()) {
        ParamTree tiles = ParamTree::list();
        for (const SeaTile& tile : data.cascade) {
          ParamTree entry = ParamTree::object();
          entry.set("size_m", tile.size_m);
          entry.set("n", static_cast<std::int64_t>(tile.n));
          tiles.push(std::move(entry));
        }
        tree.set("cascade", std::move(tiles));
      }
      ParamTree second = ParamTree::object();
      set_if(second, "enabled", s.second_order.enabled);
      set_if(second, "rank", s.second_order.rank);
      if (second.size()) tree.set("second_order", std::move(second));
      set_if(tree, "max_device_bytes", s.max_device_bytes);
      return tree;
    }

    // `sea.clutter` as the clutter model's params, without the keys the scenario derives.
    ParamTree clutter_tree(const SeaClutter& c) {
      ParamTree tree = ParamTree::object();
      tree.set("seed", c.seed);
      ParamTree region = ParamTree::object();
      region.set("origin_m", pair(c.region.origin_m));
      region.set("extent_m", pair(c.region.extent_m));
      tree.set("region", std::move(region));
      tree.set("patch_spacing_m", c.patch_spacing_m);
      set_if(tree, "frequency_hz", c.frequency_hz);
      // The switches, all five, when one is off (the model's default is every one on).
      const SeaComponents& on = c.components;
      if (!(on.bragg && on.specular && on.breaking && on.modulation && on.speckle)) {
        ParamTree components = ParamTree::object();
        components.set("bragg", on.bragg);
        components.set("specular", on.specular);
        components.set("breaking", on.breaking);
        components.set("modulation", on.modulation);
        components.set("speckle", on.speckle);
        tree.set("components", std::move(components));
      }
      set_if(tree, "breaker_pool_capacity", c.breaker_pool_capacity);
      set_if(tree, "sea_time_step_s", c.sea_time_step_s);
      return tree;
    }

    void refuse(config::Error& error, const std::string& path, const std::string& message) {
      std::snprintf(error.path, sizeof(error.path), "%s", path.c_str());
      std::snprintf(error.message, sizeof(error.message), "%s", message.c_str());
    }

    // The checks the model params cannot carry: finite numbers and an epoch at or above 0. The
    // first refusal's path, or empty.
    std::string unreadable(const Sea& in, const char*& message) {
      const OceanSurface& s = in.surface;
      message = "must be finite";
      const auto finite = [](const std::optional<double>& value) {
        return !value || std::isfinite(*value);
      };
      const auto finite2 = [](const std::array<double, 2>& value) {
        return std::isfinite(value[0]) && std::isfinite(value[1]);
      };
      const auto finite_pair = [&](const std::optional<std::array<double, 2>>& value) {
        return !value || finite2(*value);
      };
      if (!finite(s.direction_deg)) return "sea.surface.direction_deg";
      if (!finite_pair(s.current_mps)) return "sea.surface.current_mps";
      if (!finite(s.choppiness)) return "sea.surface.choppiness";
      if (!finite(s.mean_level_m)) return "sea.surface.mean_level_m";
      const std::pair<const std::optional<double>*, const char*> overrides[] = {
          {&s.overrides.hs_m, "sea.surface.overrides.hs_m"},
          {&s.overrides.tp_s, "sea.surface.overrides.tp_s"},
          {&s.overrides.gamma, "sea.surface.overrides.gamma"},
          {&s.overrides.spreading_s_max, "sea.surface.overrides.spreading_s_max"},
          {&s.overrides.wind_speed_mps, "sea.surface.overrides.wind_speed_mps"}};
      for (const auto& [value, path] : overrides)
        if (!finite(*value)) return path;
      if (!finite_pair(s.region.center_m)) return "sea.surface.region.center_m";
      if (!finite_pair(s.region.extent_m)) return "sea.surface.region.extent_m";
      if (!finite(s.region.spacing_m)) return "sea.surface.region.spacing_m";
      for (std::size_t i = 0; i < s.cascade.size(); ++i)
        if (!std::isfinite(s.cascade[i].size_m))
          return "sea.surface.cascade[" + std::to_string(i) + "].size_m";
      if (s.epoch && s.epoch->gps_ns < 0) {
        message = "must be at or above 0";
        return "sea.surface.epoch";
      }
      if (!in.clutter) return {};
      const SeaClutter& c = *in.clutter;
      if (!finite2(c.region.origin_m)) return "sea.clutter.region.origin_m";
      if (!finite2(c.region.extent_m)) return "sea.clutter.region.extent_m";
      if (!std::isfinite(c.patch_spacing_m)) return "sea.clutter.patch_spacing_m";
      if (!finite(c.frequency_hz)) return "sea.clutter.frequency_hz";
      if (!finite(c.sea_time_step_s)) return "sea.clutter.sea_time_step_s";
      return {};
    }

    // The first space-separated word of `text`; `text` keeps what follows it.
    std::string_view next_word(std::string_view& text) {
      const std::size_t end = text.find(' ');
      const std::string_view first = text.substr(0, end);
      text = end == std::string_view::npos ? std::string_view() : text.substr(end + 1);
      return first;
    }

    // Whether `key` (its part before the first '.') is one of `keys`.
    template <std::size_t N>
    bool known(std::string_view key, const std::array<std::string_view, N>& keys) {
      const std::string_view head = key.substr(0, key.find('.'));
      return std::ranges::any_of(keys,
                                 [&](std::string_view candidate) { return head == candidate; });
    }

    constexpr std::array<std::string_view, 12> kSurfaceKeys{"epoch_gps_ns",
                                                            "seed",
                                                            "sea_state",
                                                            "direction_deg",
                                                            "current_mps",
                                                            "choppiness",
                                                            "mean_level_m",
                                                            "overrides",
                                                            "region",
                                                            "cascade",
                                                            "second_order",
                                                            "max_device_bytes"};
    constexpr std::array<std::string_view, 8> kClutterKeys{"seed",
                                                           "patch_spacing_m",
                                                           "frequency_hz",
                                                           "components",
                                                           "breaker_pool_capacity",
                                                           "max_block_rows",
                                                           "sea_time_step_s",
                                                           "diagnostics"};

    // A factory's IModel, deleted when it leaves scope (no device state is ever made here).
    struct Deleter {
      void operator()(IModel* model) const noexcept { delete model; }
    };
    using Owned = std::unique_ptr<IModel, Deleter>;
  }  // namespace

  std::string sea_field(std::string_view message, std::string_view fallback) {
    std::string_view rest = message;
    // The cascade plan's messages start "cascade: ...".
    if (message.starts_with("cascade:")) return "sea.surface.cascade";
    const std::string_view first = next_word(rest);
    const std::string_view second = next_word(rest);
    if (first == "ocean" && second == "surface") {
      const std::string_view key = next_word(rest);
      if (key.starts_with("cascade")) return "sea.surface.cascade";
      if (key == "time") return "sea.surface.epoch";
      if (known(key, kSurfaceKeys))
        return key == "epoch_gps_ns" ? "sea.surface.epoch" : "sea.surface." + std::string(key);
      return std::string(fallback);
    }
    if (first == "sea" && second == "clutter") {
      const std::string_view key = next_word(rest);
      // The region's messages name the region ("sea clutter region origin_m must ...").
      if (key == "region") {
        const std::string_view part = next_word(rest);
        return part == "origin_m" || part == "extent_m" ? "sea.clutter.region." + std::string(part)
                                                        : std::string("sea.clutter.region");
      }
      if (key == "component") return "sea.clutter.components";
      if (key == "carriers") return "sea.clutter";
      if (known(key, kClutterKeys)) return "sea.clutter." + std::string(key);
      return std::string(fallback);
    }
    return std::string(fallback);
  }

  ParamTree sea_section(const SeaData& sea, Epoch epoch, std::optional<Epoch> origin) {
    ParamTree surface = surface_tree(sea);
    const std::optional<Epoch>& own = sea.value.surface.epoch;
    std::optional<std::int64_t> time_origin;
    if (own)
      time_origin = own->gps_ns;
    else if (origin && origin->gps_ns != epoch.gps_ns)
      time_origin = origin->gps_ns;
    ParamTree section = ParamTree::object();
    if (time_origin) {
      // First, as the scenario expands it.
      ParamTree ordered = ParamTree::object();
      ordered.set("epoch_gps_ns", *time_origin);
      for (const auto& [key, value] : surface.entries()) ordered.set(key, value);
      surface = std::move(ordered);
    }
    section.set("surface", std::move(surface));
    if (sea.value.clutter) section.set("clutter", clutter_tree(*sea.value.clutter));
    if (!sea.hulls.empty()) {
      ParamTree hulls = ParamTree::list();
      for (const std::size_t mesh : sea.hulls) hulls.push(ParamTree("m" + std::to_string(mesh)));
      section.set("hulls", std::move(hulls));
    }
    return section;
  }

  std::int64_t sea_block(const ConfigData& config) noexcept {
    const std::int64_t authored = config.advanced.pulses_per_block;
    return authored > 0 ? authored : std::min(config.timing.value.pulses, kSeaDefaultBlock);
  }

  Status own_sea(const Sea& in, double carrier_hz, SeaData& out, config::Error& error) noexcept {
    try {
      const char* message = "";
      const std::string path = unreadable(in, message);
      if (!path.empty()) {
        refuse(error, path, message);
        return invalid("a Simulator input is outside its range");
      }
      SeaData data;
      data.value = in;
      data.cascade.assign(in.surface.cascade.begin(), in.surface.cascade.end());
      data.value.surface.cascade = {};
      data.hulls.assign(in.hulls.begin(), in.hulls.end());
      data.value.hulls = {};
      // The models' own factories on the params the pipeline gets (the epoch and the block
      // size take any accepted value: no rule reads them), with the model's message at the field
      // it names.
      ParamTree surface = surface_tree(data);
      surface.set("epoch_gps_ns", std::int64_t{0});
      IModel* made = nullptr;
      Status status =
          ocean_surface::create_ocean_model<ocean_surface::SeaModel>(surface.view(), made);
      const Owned sea(made);
      if (!is_ok(status)) {
        const std::string_view text = status.message ? status.message : "";
        refuse(error, sea_field(text, "sea.surface"), std::string(text));
        return status.code == StatusCode::out_of_memory
                   ? failure(StatusCode::out_of_memory, "the Simulator is out of memory")
                   : invalid("a Simulator input is outside its range");
      }
      // Without its clutter the sea is the surface alone.
      if (!data.value.clutter) {
        out = std::move(data);
        return success();
      }
      ParamTree clutter = clutter_tree(*data.value.clutter);
      if (!data.value.clutter->frequency_hz) clutter.set("frequency_hz", carrier_hz);
      clutter.set("max_block_rows", kSeaDefaultBlock);
      made = nullptr;
      status = sea_clutter::create_ocean_mechanism(clutter.view(), made);
      const Owned mechanism(made);
      if (!is_ok(status)) {
        const std::string_view text = status.message ? status.message : "";
        // Without frequency_hz the clutter's frequency is the carrier.
        std::string field = sea_field(text, "sea.clutter");
        if (field == "sea.clutter.frequency_hz" && !data.value.clutter->frequency_hz)
          field = "waveform.carrier_hz";
        refuse(error, field, std::string(text));
        return status.code == StatusCode::out_of_memory
                   ? failure(StatusCode::out_of_memory, "the Simulator is out of memory")
                   : invalid("a Simulator input is outside its range");
      }
      // The clutter samples the sea's wind when it is prepared and refuses a wind that is not
      // above 0: the sea's U10 toward the waves, as the sea model holds it (float components).
      const ocean_surface::SeaParameters& parameters =
          static_cast<const ocean_surface::SeaModel*>(sea.get())->parameters();
      const auto wind_x =
          static_cast<float>(parameters.wind_speed_mps * std::cos(parameters.direction_rad));
      const auto wind_y =
          static_cast<float>(parameters.wind_speed_mps * std::sin(parameters.direction_rad));
      const double wind_mps = std::hypot(static_cast<double>(wind_x), static_cast<double>(wind_y));
      if (!(wind_mps > 0)) {
        refuse(error,
               "sea.surface.overrides.wind_speed_mps",
               "the sea clutter needs a sea with a wind above 0");
        return invalid("a Simulator input is outside its range");
      }
      out = std::move(data);
      return success();
    } catch (const std::bad_alloc&) {
      refuse(error, "", "out of memory");
      return failure(StatusCode::out_of_memory, "the Simulator is out of memory");
    } catch (...) {
      refuse(error, "", "unexpected failure");
      return failure(StatusCode::internal, "unexpected Simulator failure");
    }
  }

  Status check_sea(const ConfigData& config, config::Error& error) noexcept {
    try {
      if (!config.sea || !config.sea->value.clutter) return success();
      const SeaClutter& clutter = *config.sea->value.clutter;
      if (config.timing.value.history_pulses > 0) {
        refuse(error,
               "timing.history_pulses",
               "must be 0 with a sea: the sea clutter refuses look-back transmissions");
        return invalid("a Simulator input is outside its range");
      }
      // Every transmit row's carrier within 1% of the clutter's frequency, which is the carrier
      // itself without frequency_hz and then must be in the clutter's band.
      const double carrier_hz = config.waveform.value.carrier_hz;
      if (clutter.frequency_hz) {
        const double frequency_hz = *clutter.frequency_hz;
        if (!(std::fabs(carrier_hz - frequency_hz) <= kCarrierTolerance * frequency_hz)) {
          refuse(error,
                 "waveform.carrier_hz",
                 "the sea clutter refuses a carrier more than 1% from sea.clutter.frequency_hz");
          return invalid("a Simulator input is outside its range");
        }
      } else if (!(carrier_hz >= kLowestFrequency_hz && carrier_hz < kHighestFrequency_hz)) {
        refuse(error,
               "waveform.carrier_hz",
               "the sea clutter takes a carrier in the C band [4, 8) GHz or the X band [8, 12) "
               "GHz");
        return invalid("a Simulator input is outside its range");
      }
      // Diagonal carriers need a polarized capability on one antenna side, as the scatter stage
      // reads it from the antenna models.
      const auto polarized = [](const PatternData& pattern, const Beam& beam) {
        const AntennaPattern& p = pattern.value;
        return p.type == AntennaType::polarized || p.type == AntennaType::table ||
               (p.type == AntennaType::analytic && tilted(steered(p.pattern_to_body, beam)));
      };
      if (!polarized(config.antenna.transmit, config.transmit_beam) &&
          !polarized(config.antenna.receive, config.receive_beam)) {
        refuse(error,
               "antenna",
               "the sea clutter writes diagonal [HH, VV] carriers, which need a polarized "
               "capability on the transmit or receive antenna: a polarized or table antenna, or "
               "an analytic pattern that its mounting or beam pitches or rolls");
        return invalid("a Simulator input is outside its range");
      }
      return success();
    } catch (const std::bad_alloc&) {
      refuse(error, "", "out of memory");
      return failure(StatusCode::out_of_memory, "the Simulator is out of memory");
    } catch (...) {
      refuse(error, "", "unexpected failure");
      return failure(StatusCode::internal, "unexpected Simulator failure");
    }
  }
}  // namespace curf::simulator_detail
