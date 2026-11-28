// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Terrain in the typed configuration: its check and owned copy, its scenario section
 * (the params of curf.terrain.surface and curf.terrain.clutter), the host pre-check of a
 * layer directory, and the rules terrain adds between parts.
 *
 * The value rules are the terrain models' own: the typed check writes the model params and
 * reads them with terrain::resolve_surface_params and terrain::read_clutter_settings, as the
 * models' factories do, so no range is restated here; only what the params cannot carry (a
 * number that is not finite, a kind that is not an enumerator) is checked first. A model's
 * message names its key ("terrain spacing_m must be ...", "terrain clutter canopy_layers must
 * be ..."), which terrain_field turns into the typed field. The rules that need the layer grid,
 * the waveform or the platform (the clutter region on the grid and inside the surface, a patch
 * spacing that divides the layer spacing, the automatic spacing and visibility interval) are the
 * clutter's at bind or prepare, which the pipeline reports and the Simulator names at the typed
 * part (typed_pipeline_path).
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <curf/simulator/config/params.hpp>
#include <curf_internal/json.hpp>
#include <filesystem>
#include <fstream>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

#include "internal.hpp"
#include "mechanism/clutter_settings.hpp"
#include "model/surface_params.hpp"
#include "physics/sigma0_tables.hpp"
#include "placement/placement_model.hpp"

namespace curf::simulator_detail {
  namespace {
    constexpr const char* kPresets[] = {"flat_farmland", "rolling_mixed", "hilly_forest"};
    constexpr const char* kStyles[] = {"flat", "rolling", "hilly"};
    // The layer manifest's name and the nesting the host reading allows: the model's own layer
    // reader's (kManifestMaxDepth, src/simulation/terrain/layers/layer_files.cpp).
    constexpr const char* kManifest = "layers.json";
    constexpr int kManifestDepth = 64;

    ParamTree pair(const std::array<double, 2>& value) {
      return ParamTree::list({value[0], value[1]});
    }

    void set_if(ParamTree& tree, std::string_view key, const std::optional<double>& value) {
      if (value) tree.set(key, *value);
    }
    void set_if(ParamTree& tree, std::string_view key, const std::optional<bool>& value) {
      if (value) tree.set(key, *value);
    }

    // `terrain.surface` as the surface model's params.
    ParamTree surface_tree(const TerrainData& data) {
      const TerrainSurface& s = data.value.surface;
      ParamTree tree = ParamTree::object();
      tree.set("seed", s.seed);
      tree.set("origin_m", pair(s.origin_m));
      tree.set("extent_m", pair(s.extent_m));
      tree.set("spacing_m", s.spacing_m);
      tree.set("preset", kPresets[static_cast<int>(s.preset)]);
      ParamTree relief = ParamTree::object();
      if (s.terrain.style) relief.set("style", kStyles[static_cast<int>(*s.terrain.style)]);
      set_if(relief, "elevation_range_m", s.terrain.elevation_range_m);
      set_if(relief, "roughness", s.terrain.roughness);
      set_if(relief, "rolloff_length_m", s.terrain.rolloff_length_m);
      if (relief.size()) tree.set("terrain", std::move(relief));
      const SurfaceCover& c = s.land_cover;
      ParamTree cover = ParamTree::object();
      if (c.fractions) {
        const LandCoverFractions& f = *c.fractions;
        ParamTree fractions = ParamTree::object();
        fractions.set("bare_soil", f.bare_soil);
        fractions.set("grass", f.grass);
        fractions.set("crop", f.crop);
        fractions.set("shrub", f.shrub);
        fractions.set("forest_broadleaf", f.forest_broadleaf);
        fractions.set("forest_conifer", f.forest_conifer);
        fractions.set("water", f.water);
        fractions.set("road", f.road);
        cover.set("fractions", std::move(fractions));
      }
      set_if(cover, "parcel_size_m", c.parcel_size_m);
      set_if(cover, "road_width_m", c.road_width_m);
      set_if(cover, "forest_clumping", c.forest_clumping);
      set_if(cover, "terrain_preference", c.terrain_preference);
      set_if(cover, "isolated_trees_per_km2", c.isolated_trees_per_km2);
      set_if(cover, "stand_spacing", c.stand_spacing);
      set_if(cover, "height_correlation_m", c.height_correlation_m);
      ParamTree hedgerows = ParamTree::object();
      set_if(hedgerows, "enabled", c.hedgerows.enabled);
      set_if(hedgerows, "gap_fraction", c.hedgerows.gap_fraction);
      if (hedgerows.size()) cover.set("hedgerows", std::move(hedgerows));
      set_if(cover, "riparian", c.riparian);
      set_if(cover, "river", c.river);
      if (cover.size()) tree.set("land_cover", std::move(cover));
      ParamTree soil = ParamTree::object();
      set_if(soil, "moisture_mean", s.soil.moisture_mean);
      set_if(soil, "valley_wetness", s.soil.valley_wetness);
      if (s.soil.rms_height_m) soil.set("rms_height_m", pair(*s.soil.rms_height_m));
      if (s.soil.correlation_length_m)
        soil.set("correlation_length_m", pair(*s.soil.correlation_length_m));
      if (soil.size()) tree.set("soil", std::move(soil));
      const VegetationTemplates& t = s.templates;
      ParamTree foliage = ParamTree::object();
      set_if(foliage, "tree_db", t.foliage_variation.tree_db);
      set_if(foliage, "clump_db", t.foliage_variation.clump_db);
      set_if(foliage, "clump_scale_m", t.foliage_variation.clump_scale_m);
      ParamTree templates = ParamTree::object();
      set_if(templates, "variations", t.variations);
      set_if(templates, "crown_scale", t.crown_scale);
      if (foliage.size()) templates.set("foliage_variation", std::move(foliage));
      if (templates.size()) tree.set("templates", std::move(templates));
      if (!data.layers_import.empty()) tree.set("layers_import", data.layers_import);
      return tree;
    }

    // `terrain.clutter` as the clutter model's params.
    ParamTree clutter_tree(const TerrainClutter& c) {
      ParamTree tree = ParamTree::object();
      tree.set("seed", c.seed);
      ParamTree region = ParamTree::object();
      region.set("origin_m", pair(c.region.origin_m));
      region.set("extent_m", pair(c.region.extent_m));
      tree.set("region", std::move(region));
      set_if(tree, "patch_spacing_m", c.patch_spacing_m);
      tree.set("canopy_layers", static_cast<std::int64_t>(c.canopy_layers));
      // The switches, all five, when one is off (the model's default is every one on).
      const TerrainComponents& on = c.components;
      if (!(on.ground && on.canopy && on.trunk && on.shadow && on.motion)) {
        ParamTree components = ParamTree::object();
        components.set("ground", on.ground);
        components.set("canopy", on.canopy);
        components.set("trunk", on.trunk);
        components.set("shadow", on.shadow);
        components.set("motion", on.motion);
        tree.set("components", std::move(components));
      }
      tree.set("wind_mps", c.wind_mps);
      if (c.visibility_interval_ns) tree.set("visibility_interval_ns", *c.visibility_interval_ns);
      set_if(tree, "footprint_radius_m", c.footprint_radius_m);
      tree.set("max_tile_carriers", c.max_tile_carriers);
      if (c.max_trunks) tree.set("max_trunks", *c.max_trunks);
      tree.set("max_block_rows", c.max_block_rows);
      return tree;
    }

    // One object as the placement model's params (the scenario's `terrain.objects.<name>`
    // without `shadow`), each optional value only when set.
    ParamTree object_tree(const TerrainObject& o) {
      ParamTree tree = ParamTree::object();
      tree.set("position_m", pair(o.position_m));
      set_if(tree, "heading_deg", o.heading_deg);
      if (o.mode) tree.set("mode", *o.mode == ObjectMode::conform ? "conform" : "upright");
      tree.set("footprint_m", pair(o.footprint_m));
      tree.set("height_m", o.height_m);
      set_if(tree, "base_offset_m", o.base_offset_m);
      return tree;
    }

    // The typed field a placement model's message names ("placement height_m must ...").
    std::string object_field(std::string_view message, const std::string& base) {
      for (const char* key :
           {"footprint", "height_m", "mode", "position_m", "heading_deg", "base_offset_m"})
        if (message.find(key) != std::string_view::npos)
          return base + "." + (std::string_view(key) == "footprint" ? "footprint_m" : key);
      return base;
    }

    void refuse(config::Error& error, const std::string& path, const std::string& message) {
      std::snprintf(error.path, sizeof(error.path), "%s", path.c_str());
      std::snprintf(error.message, sizeof(error.message), "%s", message.c_str());
    }

    // The checks the model params cannot carry: finite numbers and known kinds. The first
    // refusal's path, or empty.
    std::string unreadable(const Terrain& in, const char*& message) {
      const TerrainSurface& s = in.surface;
      const TerrainClutter& c = in.clutter;
      message = "must be finite";
      const auto finite2 = [](const std::array<double, 2>& value) {
        return std::isfinite(value[0]) && std::isfinite(value[1]);
      };
      const auto finite = [](const std::optional<double>& value) {
        return !value || std::isfinite(*value);
      };
      if (!finite2(s.origin_m)) return "terrain.surface.origin_m";
      if (!finite2(s.extent_m)) return "terrain.surface.extent_m";
      if (!std::isfinite(s.spacing_m)) return "terrain.surface.spacing_m";
      if (!finite(s.terrain.elevation_range_m)) return "terrain.surface.terrain.elevation_range_m";
      if (!finite(s.terrain.roughness)) return "terrain.surface.terrain.roughness";
      if (!finite(s.terrain.rolloff_length_m)) return "terrain.surface.terrain.rolloff_length_m";
      const SurfaceCover& cover = s.land_cover;
      if (cover.fractions) {
        const LandCoverFractions& f = *cover.fractions;
        for (const double value : {f.bare_soil,
                                   f.grass,
                                   f.crop,
                                   f.shrub,
                                   f.forest_broadleaf,
                                   f.forest_conifer,
                                   f.water,
                                   f.road})
          if (!std::isfinite(value)) return "terrain.surface.land_cover.fractions";
      }
      const std::pair<const std::optional<double>*, const char*> scalars[] = {
          {&cover.parcel_size_m, "terrain.surface.land_cover.parcel_size_m"},
          {&cover.road_width_m, "terrain.surface.land_cover.road_width_m"},
          {&cover.forest_clumping, "terrain.surface.land_cover.forest_clumping"},
          {&cover.terrain_preference, "terrain.surface.land_cover.terrain_preference"},
          {&cover.isolated_trees_per_km2, "terrain.surface.land_cover.isolated_trees_per_km2"},
          {&cover.stand_spacing, "terrain.surface.land_cover.stand_spacing"},
          {&cover.height_correlation_m, "terrain.surface.land_cover.height_correlation_m"},
          {&cover.hedgerows.gap_fraction, "terrain.surface.land_cover.hedgerows.gap_fraction"}};
      for (const auto& [value, path] : scalars)
        if (!finite(*value)) return path;
      const auto finite_pair = [&](const std::optional<std::array<double, 2>>& value) {
        return !value || finite2(*value);
      };
      if (!finite(s.soil.moisture_mean)) return "terrain.surface.soil.moisture_mean";
      if (!finite(s.soil.valley_wetness)) return "terrain.surface.soil.valley_wetness";
      if (!finite_pair(s.soil.rms_height_m)) return "terrain.surface.soil.rms_height_m";
      if (!finite_pair(s.soil.correlation_length_m))
        return "terrain.surface.soil.correlation_length_m";
      if (!finite(s.templates.crown_scale)) return "terrain.surface.templates.crown_scale";
      const FoliageVariation& foliage = s.templates.foliage_variation;
      if (!finite(foliage.tree_db)) return "terrain.surface.templates.foliage_variation.tree_db";
      if (!finite(foliage.clump_db)) return "terrain.surface.templates.foliage_variation.clump_db";
      if (!finite(foliage.clump_scale_m))
        return "terrain.surface.templates.foliage_variation.clump_scale_m";
      if (!finite2(c.region.origin_m)) return "terrain.clutter.region.origin_m";
      if (!finite2(c.region.extent_m)) return "terrain.clutter.region.extent_m";
      if (!finite(c.patch_spacing_m)) return "terrain.clutter.patch_spacing_m";
      if (!std::isfinite(c.wind_mps)) return "terrain.clutter.wind_mps";
      if (!finite(c.footprint_radius_m)) return "terrain.clutter.footprint_radius_m";
      if (s.preset > SurfacePreset::hilly_forest) {
        message = "is not a surface preset";
        return "terrain.surface.preset";
      }
      if (s.terrain.style && *s.terrain.style > ReliefStyle::hilly) {
        message = "is not a relief style";
        return "terrain.surface.terrain.style";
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

    // Whether `key` (its part before the first '.') is one of `keys`.
    template <std::size_t N>
    bool known(std::string_view key, const std::array<std::string_view, N>& keys) {
      const std::string_view head = key.substr(0, key.find('.'));
      return std::ranges::any_of(keys,
                                 [&](std::string_view candidate) { return head == candidate; });
    }

    constexpr std::array<std::string_view, 10> kSurfaceKeys{"seed",
                                                            "origin_m",
                                                            "extent_m",
                                                            "spacing_m",
                                                            "preset",
                                                            "terrain",
                                                            "land_cover",
                                                            "soil",
                                                            "templates",
                                                            "layers_import"};
    constexpr std::array<std::string_view, 12> kClutterKeys{"seed",
                                                            "region",
                                                            "patch_spacing_m",
                                                            "canopy_layers",
                                                            "components",
                                                            "wind_mps",
                                                            "visibility_interval_ns",
                                                            "footprint_radius_m",
                                                            "max_tile_carriers",
                                                            "max_trunks",
                                                            "max_block_rows",
                                                            "motion_reference_epoch_gps_ns"};
  }  // namespace

  std::string terrain_field(std::string_view message, std::string_view fallback) {
    std::string_view rest = message;
    if (next_word(rest) != "terrain") return std::string(fallback);
    const std::string_view first = next_word(rest);
    if (first == "clutter") {
      const std::string_view key = next_word(rest);
      // The clutter region's messages name the region ("terrain clutter region ...").
      if (key == "region") return "terrain.clutter.region";
      if (known(key, kClutterKeys)) return "terrain.clutter." + std::string(key);
      return std::string(fallback);
    }
    if (known(first, kSurfaceKeys)) return "terrain.surface." + std::string(first);
    return std::string(fallback);
  }

  ParamTree terrain_section(const TerrainData& terrain) {
    ParamTree section = ParamTree::object();
    section.set("surface", surface_tree(terrain));
    section.set("clutter", clutter_tree(terrain.value.clutter));
    if (!terrain.objects.empty()) {
      ParamTree objects = ParamTree::object();
      for (std::size_t i = 0; i < terrain.objects.size(); ++i) {
        ParamTree entry = object_tree(terrain.objects[i]);
        if (!terrain.objects[i].shadow) entry.set("shadow", false);
        objects.set("o" + std::to_string(i), std::move(entry));
      }
      section.set("objects", std::move(objects));
    }
    return section;
  }

  bool layers_readable(const std::string& directory,
                       std::string& message,
                       std::vector<MeshFile>* stamps) {
    namespace fs = std::filesystem;
    const auto readable = [&](const fs::path& path) {
      std::error_code error;
      if (!fs::is_regular_file(path, error)) return false;
      std::ifstream stream(path, std::ios::binary);
      if (!stream.good()) return false;
      if (stamps == nullptr) return true;
      MeshFile& file = stamps->emplace_back();
      file.field = "terrain.surface.layers_import";
      file.path = path.lexically_normal().string();
      return file_stamp(file.path, file.size, file.modified_ns, file.inode);
    };
    const fs::path root(directory);
    const fs::path manifest_path = root / kManifest;
    if (!readable(manifest_path)) {
      message =
          "must be a directory holding a readable layers.json (" + manifest_path.string() + ")";
      return false;
    }
    std::ifstream stream(manifest_path, std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(stream)),
                           std::istreambuf_iterator<char>());
    internal::JsonValue manifest;
    std::string parse_error;
    if (!internal::parse_json(text, manifest, parse_error, kManifestDepth) ||
        !manifest.is(internal::JsonValue::Kind::object)) {
      message = "holds a layers.json that is not a JSON object: " + parse_error;
      return false;
    }
    const auto listed = [&](const internal::JsonValue* entry) {
      const internal::JsonValue* file = entry ? entry->find("file") : nullptr;
      if (file == nullptr || !file->is(internal::JsonValue::Kind::string)) return true;
      if (readable(root / file->text)) return true;
      message =
          "lists the file " + file->text + ", which is not a readable regular file in " + directory;
      return false;
    };
    if (const internal::JsonValue* layers = manifest.find("layers");
        layers && layers->is(internal::JsonValue::Kind::array))
      for (const internal::JsonValue& entry : layers->items)
        if (!listed(&entry)) return false;
    return listed(manifest.find("instances"));
  }

  Status own_terrain(const Terrain& in, TerrainData& out, config::Error& error) noexcept {
    try {
      const char* message = "";
      const std::string path = unreadable(in, message);
      if (!path.empty()) {
        refuse(error, path, message);
        return invalid("a Simulator input is outside its range");
      }
      TerrainData data;
      data.value = in;
      data.layers_import = absolute_path(in.surface.layers_import);
      data.value.surface.layers_import = {};
      // The layer directory as setup() reads it: the manifest and every file it lists, stamped
      // (check_terrain refuses a dwell after any of them changed).
      if (!data.layers_import.empty()) {
        std::string detail;
        if (!layers_readable(data.layers_import, detail, &data.layer_files)) {
          refuse(error, "terrain.surface.layers_import", detail);
          return invalid("a Simulator input is outside its range");
        }
      }
      data.objects.assign(in.objects.begin(), in.objects.end());
      data.value.objects = {};
      // Each object: finite numbers and a known mode, then the placement model's own reading.
      for (std::size_t i = 0; i < data.objects.size(); ++i) {
        const TerrainObject& o = data.objects[i];
        const std::string base = "terrain.objects[" + std::to_string(i) + "]";
        const auto finite_or = [](const std::optional<double>& value) {
          return !value || std::isfinite(*value);
        };
        std::string field;
        if (!std::isfinite(o.position_m[0]) || !std::isfinite(o.position_m[1]))
          field = base + ".position_m";
        else if (!std::isfinite(o.footprint_m[0]) || !std::isfinite(o.footprint_m[1]))
          field = base + ".footprint_m";
        else if (!std::isfinite(o.height_m))
          field = base + ".height_m";
        else if (!finite_or(o.heading_deg))
          field = base + ".heading_deg";
        else if (!finite_or(o.base_offset_m))
          field = base + ".base_offset_m";
        if (!field.empty()) {
          refuse(error, field, "must be finite");
          return invalid("a Simulator input is outside its range");
        }
        if (o.mode && *o.mode > ObjectMode::conform) {
          refuse(error, base + ".mode", "is not an enumerator");
          return invalid("a Simulator input is outside its range");
        }
        try {
          const ParamTree params = object_tree(o);
          const terrain::TerrainPlacementModel placement(params.view());
          (void)placement;
        } catch (const ParamError& refusal) {
          const std::string_view text = refusal.message ? refusal.message : "";
          refuse(error, object_field(text, base), std::string(text));
          return invalid("a Simulator input is outside its range");
        }
      }
      // The models' own reading of their params: the value ranges and the surface's grid,
      // with the model's message at the field it names.
      try {
        const ParamTree surface = surface_tree(data);
        (void)terrain::resolve_surface_params(surface.view());
        const ParamTree clutter = clutter_tree(data.value.clutter);
        (void)terrain::read_clutter_settings(clutter.view());
      } catch (const ParamError& refusal) {
        const std::string_view text = refusal.message ? refusal.message : "";
        refuse(error, terrain_field(text, "terrain"), std::string(text));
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

  Status check_terrain(const ConfigData& config, config::Error& error) noexcept {
    try {
      if (!config.terrain) return success();
      const TerrainClutter& clutter = config.terrain->value.clutter;
      // The clutter binds to the band of the timeline's carrier and refuses a row outside it.
      terrain::Band band = terrain::Band::x;
      if (!is_ok(terrain::band_of(config.waveform.value.carrier_hz, band))) {
        refuse(error,
               "waveform.carrier_hz",
               "terrain clutter takes a carrier in the C band [4, 8) GHz or the X band [8, 12) "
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
               "terrain clutter writes diagonal [HH, VV] carriers, which need a polarized "
               "capability on the transmit or receive antenna: a polarized or table antenna, or "
               "an analytic pattern that its mounting or beam pitches or rolls");
        return invalid("a Simulator input is outside its range");
      }
      if (config.advanced.pulses_per_block > clutter.max_block_rows) {
        refuse(error,
               "advanced.pulses_per_block",
               "exceeds terrain.clutter.max_block_rows: the terrain clutter refuses a block with "
               "more transmit rows");
        return invalid("a Simulator input is outside its range");
      }
      if (clutter.footprint_radius_m && !frequency_domain(config)) {
        refuse(error,
               "terrain.clutter.footprint_radius_m",
               "footprint culling reads each window's scene reference point, which only "
               "frequency-domain blocks carry");
        return unsupported("the Simulator does not support this request");
      }
      for (const MeshFile& file : config.terrain->layer_files) {
        std::uintmax_t size = 0, inode = 0;
        std::int64_t modified_ns = 0;
        if (!file_stamp(file.path, size, modified_ns, inode) || size != file.size ||
            modified_ns != file.modified_ns || inode != file.inode) {
          refuse(error,
                 file.field,
                 "changed since setup() (" + file.path +
                     "): the layer directory's files must stay as setup() read them while the "
                     "Simulator builds pipelines from them; call setup() again to import "
                     "changed layers");
          return invalid("a Simulator input is outside its range");
        }
      }
      if (!config.terrain->layers_import.empty()) {
        std::string detail;
        if (!layers_readable(config.terrain->layers_import, detail)) {
          refuse(error, "terrain.surface.layers_import", detail);
          return invalid("a Simulator input is outside its range");
        }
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
