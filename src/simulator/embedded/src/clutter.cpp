// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Land clutter in the typed configuration: its check and owned copy, its scenario
 * section and model params, and the host pre-check of the per-block geometry rules for a
 * transmitter that stands still.
 *
 * The value rules are the land clutter model's own: the typed check writes the model params and
 * reads them with land_clutter::parse_clutter, as the model's factory does, so no range is
 * restated here; only what the params cannot carry (a number that is not finite, a kind that is
 * not an enumerator) is checked first. The rules that need the carrier, the waveform's bandwidth
 * or the patch lattice (a preset or wind outside its band, an automatic spacing without
 * bandwidth, a patch total above max_patches) are the model's at bind, which the composer
 * reports at configure under "$.models.clutter.params..." and the Simulator names at the typed
 * part (typed_pipeline_path).
 */
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <curf/core/constants.hpp>
#include <curf/simulation/land/reflectivity.hpp>
#include <limits>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "clutter/regions.hpp"
#include "internal.hpp"
#include "stage/regions.hpp"

namespace curf::simulator_detail {
  namespace {
    constexpr const char* kCovers[] = {"urban",
                                       "mountains",
                                       "forest_high_relief",
                                       "forest_low_relief",
                                       "agricultural_high_relief",
                                       "agricultural_moderate_relief",
                                       "agricultural_low_relief",
                                       "desert_marsh_grassland"};
    constexpr const char* kFamilies[] = {"k", "weibull", "lognormal", "rayleigh"};

    std::string region_path(std::size_t index) {
      return "clutter.regions[" + std::to_string(index) + "]";
    }

    ParamTree pair(const std::array<double, 2>& value) {
      return ParamTree::list({value[0], value[1]});
    }

    ParamTree reals(const std::vector<double>& values) {
      ParamTree list = ParamTree::list();
      for (const double value : values) list.push(value);
      return list;
    }

    // One region as the scenario's or the model's params.
    ParamTree region_tree(const ClutterRegionData& data, bool model_form) {
      const ClutterRegion& region = data.value;
      ParamTree tree = ParamTree::object();
      ParamTree shape = ParamTree::object();
      if (region.shape.kind == ClutterShapeKind::polygon) {
        ParamTree vertices = ParamTree::list();
        for (const std::array<double, 2>& vertex : data.polygon) vertices.push(pair(vertex));
        shape.set("polygon", std::move(vertices));
      } else {
        const ClutterAnnulus& annulus = region.shape.annulus;
        ParamTree value = ParamTree::object();
        value.set("center_m", pair(annulus.center_m));
        value.set("range_m", pair(annulus.range_m));
        if (annulus.azimuth_deg) value.set("azimuth_deg", pair(*annulus.azimuth_deg));
        shape.set("annulus", std::move(value));
      }
      tree.set("shape", std::move(shape));
      const ClutterTerrain& terrain = region.terrain;
      switch (terrain.kind) {
        case ClutterTerrainKind::preset: {
          const char* name = kCovers[static_cast<int>(terrain.preset)];
          if (model_form) {
            ParamTree value = ParamTree::object();
            value.set("preset", name);
            tree.set("terrain", std::move(value));
          } else {
            tree.set("terrain", name);
          }
          break;
        }
        case ClutterTerrainKind::gamma: {
          ParamTree value = ParamTree::object();
          value.set("gamma_db", terrain.gamma_db);
          tree.set("terrain", std::move(value));
          break;
        }
        case ClutterTerrainKind::sigma0_table: {
          ParamTree table = ParamTree::object();
          table.set("grazing_deg", reals(data.grazing_deg));
          table.set("sigma0_db", reals(data.sigma0_db));
          ParamTree value = ParamTree::object();
          value.set("sigma0_table", std::move(table));
          tree.set("terrain", std::move(value));
          break;
        }
      }
      if (region.distribution) {
        ParamTree distribution = ParamTree::object();
        distribution.set("family", kFamilies[static_cast<int>(region.distribution->family)]);
        if (region.distribution->family != ClutterFamily::rayleigh)
          distribution.set("shape", region.distribution->shape);
        tree.set("distribution", std::move(distribution));
      }
      if (region.wind_mps != 0) tree.set("wind_mps", region.wind_mps);
      if (region.patch_spacing_m) tree.set("patch_spacing_m", *region.patch_spacing_m);
      tree.set("seed", region.seed);
      return tree;
    }

    // `path` relative to the model's params ("$.params.regions[0].seed") as the typed part
    // ("clutter.regions[0].seed"); "clutter" for any other text.
    std::string typed_from_model(std::string_view message, std::string& detail) {
      constexpr std::string_view kParams = "$.params";
      const std::size_t separator = message.find(": ");
      if (message.starts_with(kParams) && separator != std::string_view::npos) {
        detail = std::string(message.substr(separator + 2));
        return "clutter" + std::string(message.substr(kParams.size(), separator - kParams.size()));
      }
      detail = std::string(message);
      return "clutter";
    }

    void refuse(config::Error& error, const std::string& path, const std::string& message) {
      std::snprintf(error.path, sizeof(error.path), "%s", path.c_str());
      std::snprintf(error.message, sizeof(error.message), "%s", message.c_str());
    }

    // The checks the model params cannot carry: finite numbers and known kinds. The first
    // refusal's path, or empty.
    std::string unreadable(const LandClutter& in, const char*& message) {
      if (in.regions.empty() || in.regions.size() > land_clutter::kMaxRegions) {
        message = "must hold 1 to 256 regions";
        return "clutter.regions";
      }
      message = "must be finite";
      for (std::size_t r = 0; r < in.regions.size(); ++r) {
        const ClutterRegion& region = in.regions[r];
        const std::string p = region_path(r);
        const ClutterShape& shape = region.shape;
        if (shape.kind == ClutterShapeKind::annulus) {
          const ClutterAnnulus& annulus = shape.annulus;
          for (const double value : annulus.center_m)
            if (!std::isfinite(value)) return p + ".shape.annulus.center_m";
          for (const double value : annulus.range_m)
            if (!std::isfinite(value)) return p + ".shape.annulus.range_m";
          if (annulus.azimuth_deg)
            for (const double value : *annulus.azimuth_deg)
              if (!std::isfinite(value)) return p + ".shape.annulus.azimuth_deg";
        } else if (shape.kind == ClutterShapeKind::polygon) {
          for (std::size_t k = 0; k < shape.polygon.size(); ++k)
            if (!std::isfinite(shape.polygon[k][0]) || !std::isfinite(shape.polygon[k][1]))
              return p + ".shape.polygon[" + std::to_string(k) + "]";
        } else {
          message = "is not a shape kind";
          return p + ".shape.kind";
        }
        const ClutterTerrain& terrain = region.terrain;
        switch (terrain.kind) {
          case ClutterTerrainKind::preset:
            if (terrain.preset > ClutterTerrainPreset::desert_marsh_grassland) {
              message = "is not a terrain preset";
              return p + ".terrain.preset";
            }
            break;
          case ClutterTerrainKind::gamma:
            if (!std::isfinite(terrain.gamma_db)) return p + ".terrain.gamma_db";
            break;
          case ClutterTerrainKind::sigma0_table:
            for (std::size_t k = 0; k < terrain.sigma0_table.grazing_deg.size(); ++k)
              if (!std::isfinite(terrain.sigma0_table.grazing_deg[k]))
                return p + ".terrain.sigma0_table.grazing_deg[" + std::to_string(k) + "]";
            for (std::size_t k = 0; k < terrain.sigma0_table.sigma0_db.size(); ++k)
              if (!std::isfinite(terrain.sigma0_table.sigma0_db[k]))
                return p + ".terrain.sigma0_table.sigma0_db[" + std::to_string(k) + "]";
            break;
          default:
            message = "is not a terrain kind";
            return p + ".terrain.kind";
        }
        if (const std::optional<ClutterDistribution> distribution = region.distribution) {
          if (distribution->family > ClutterFamily::rayleigh) {
            message = "is not a distribution family";
            return p + ".distribution.family";
          }
          if (distribution->family != ClutterFamily::rayleigh &&
              !std::isfinite(distribution->shape))
            return p + ".distribution.shape";
        }
        if (!std::isfinite(region.wind_mps)) return p + ".wind_mps";
        if (const std::optional<double> spacing = region.patch_spacing_m;
            spacing && !std::isfinite(*spacing))
          return p + ".patch_spacing_m";
      }
      return {};
    }

    // The bandwidth the land clutter model derives an automatic spacing from: the largest
    // finite bandwidth of the waveform's forms, at least 0, as the waveform models give it.
    double waveform_bandwidth(const ConfigData& config) {
      double bandwidth = 0;
      if (config.mode == Mode::fmcw) {
        bandwidth = std::abs(config.ramp.value.slope_hz_per_s * config.ramp.value.duration_s);
      } else {
        const Waveform& w = config.waveform.value;
        switch (w.family) {
          case WaveformFamily::lfm:
            bandwidth = w.bandwidth_hz;
            break;
          case WaveformFamily::gaussian:
            bandwidth = 1 / (2 * kPi * w.sigma_s);
            break;
          case WaveformFamily::barker13:
          case WaveformFamily::phase_code:
          case WaveformFamily::barker:
          case WaveformFamily::polyphase:
            bandwidth = 1 / w.chip_duration_s;
            break;
          case WaveformFamily::stepped_fm:
            bandwidth = static_cast<double>(w.num_steps) * w.frequency_step_hz;
            break;
          case WaveformFamily::rectangular:
          case WaveformFamily::fmcw:
          case WaveformFamily::ideal_fd:  // land clutter is refused with SAR
            break;
        }
      }
      return std::isfinite(bandwidth) ? std::max(0.0, bandwidth) : 0.0;
    }
  }  // namespace

  ParamTree clutter_section(const ClutterData& clutter, bool model_form) {
    ParamTree regions = ParamTree::list();
    for (const ClutterRegionData& region : clutter.regions)
      regions.push(region_tree(region, model_form));
    ParamTree section = ParamTree::object();
    section.set("max_patches", clutter.max_patches);
    section.set("regions", std::move(regions));
    return section;
  }

  Status own_clutter(const LandClutter& in, ClutterData& out, config::Error& error) noexcept {
    try {
      const char* message = "";
      const std::string path = unreadable(in, message);
      if (!path.empty()) {
        refuse(error, path, message);
        return invalid("a Simulator input is outside its range");
      }
      ClutterData data;
      data.max_patches = in.max_patches;
      data.regions.reserve(in.regions.size());
      for (const ClutterRegion& region : in.regions) {
        ClutterRegionData& copy = data.regions.emplace_back();
        copy.value = region;
        copy.polygon.assign(region.shape.polygon.begin(), region.shape.polygon.end());
        copy.grazing_deg.assign(region.terrain.sigma0_table.grazing_deg.begin(),
                                region.terrain.sigma0_table.grazing_deg.end());
        copy.sigma0_db.assign(region.terrain.sigma0_table.sigma0_db.begin(),
                              region.terrain.sigma0_table.sigma0_db.end());
        copy.value.shape.polygon = {};
        copy.value.terrain.sigma0_table = {};
        // Only the kind's own values are read: the others may be stale.
        if (region.shape.kind != ClutterShapeKind::polygon) copy.polygon.clear();
        if (region.terrain.kind != ClutterTerrainKind::sigma0_table) {
          copy.grazing_deg.clear();
          copy.sigma0_db.clear();
        }
      }
      // The model's own reading of its params: the value ranges, the polygon rules and the
      // sigma0 table rules, with the model's message.
      const ParamTree params = clutter_section(data, true);
      try {
        (void)land_clutter::parse_clutter(params.view());
      } catch (const Status& refusal) {
        std::string detail;
        const std::string typed = typed_from_model(refusal.message ? refusal.message : "", detail);
        refuse(error, typed, detail);
        return refusal.code == StatusCode::not_supported
                   ? unsupported("the Simulator does not support this request")
                   : invalid("a Simulator input is outside its range");
      } catch (const ParamError& refusal) {
        refuse(error, "clutter", refusal.message ? refusal.message : "");
        return invalid("a Simulator input is outside its range");
      }
      static std::atomic<std::uint64_t> serials{0};
      data.serial = serials.fetch_add(1, std::memory_order_relaxed) + 1;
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

  bool clutter_clear_of(const ConfigData& config,
                        std::span<const Vec3> transmitters,
                        std::string& path,
                        std::string& message) {
    if (!config.clutter || transmitters.empty()) return true;
    land_clutter::ClutterSpec spec;
    try {
      spec = land_clutter::parse_clutter(clutter_section(*config.clutter, true).view());
    } catch (const Status&) {
      return true;
    } catch (const ParamError&) {
      return true;
    }
    // The box around every transmit row, as the model's block check takes it.
    double x0 = std::numeric_limits<double>::infinity(), x1 = -x0, y0 = x0, y1 = -x0;
    double low_height = x0, high_height = -x0;
    for (const Vec3& position : transmitters) {
      x0 = std::min(x0, position[0]), x1 = std::max(x1, position[0]);
      y0 = std::min(y0, position[1]), y1 = std::max(y1, position[1]);
      low_height = std::min(low_height, position[2]);
      high_height = std::max(high_height, position[2]);
    }
    const double least_height = low_height > 0 ? low_height : high_height < 0 ? -high_height : 0;
    const double bandwidth = waveform_bandwidth(config);
    const double carrier_hz = config.waveform.value.carrier_hz;
    std::int64_t total = 0;
    std::vector<land_clutter::LatticeIndex> indices;
    for (std::size_t r = 0; r < spec.regions.size(); ++r) {
      const land_clutter::RegionSpec& region = spec.regions[r];
      const double spacing = region.auto_spacing
                                 ? (bandwidth > 0 ? kSpeedOfLight / (2.0 * bandwidth) : 0.0)
                                 : region.spacing_m;
      // The pipeline refuses a spacing, a band or a patch count it cannot take.
      if (!(spacing > 0) || !(spacing <= land_clutter::kMaxSpacingM)) return true;
      land_clutter::ReflectivityTable table{};
      if (!is_ok(land_clutter::build_reflectivity_table(region.terrain, carrier_hz, table)))
        return true;
      const std::int64_t remaining = spec.max_patches - total;
      indices.clear();
      std::int64_t count = 0;
      try {
        count = land_clutter::enumerate_patches(region, spacing, remaining, &indices);
      } catch (const Status&) {
        return true;
      }
      if (count == 0 || count > remaining) return true;
      total += count;
      const land_clutter::PatchBounds bounds = land_clutter::patch_bounds(region, spacing, indices);
      double nearest = 0, farthest = 0;
      land_clutter::box_distance_bounds(bounds, x0, x1, y0, y1, nearest, farthest);
      if (std::hypot(least_height, nearest) < 0.5 * spacing) {
        path = region_path(r);
        message =
            "the transmitter stands within half a patch spacing of a patch center of this "
            "region, so a patch would sit at the antenna (the land clutter model refuses such "
            "a block): keep the radar's footprint out of the region or give a finer "
            "patch_spacing_m";
        return false;
      }
      if (region.terrain.kind != land_clutter::ReflectivitySpec::Kind::table) continue;
      const double low = std::clamp(std::atan2(low_height, low_height > 0 ? farthest : nearest),
                                    0.0,
                                    land_clutter::kHalfPi);
      const double high = std::clamp(std::atan2(high_height, high_height > 0 ? nearest : farthest),
                                     0.0,
                                     land_clutter::kHalfPi);
      if (!is_ok(land_clutter::check_grazing_span(table, low, high))) {
        path = region_path(r) + ".terrain.sigma0_table";
        char text[256];
        std::snprintf(text,
                      sizeof(text),
                      "the grazing angles from the transmitter to this region's patch centers, "
                      "%.6g to %.6g deg, leave the sigma0 table (the land clutter model refuses "
                      "such a block)",
                      low * (180.0 / kPi),
                      high * (180.0 / kPi));
        message = text;
        return false;
      }
    }
    return true;
  }

  bool clutter_clear_of(const ConfigData& config,
                        std::span<const Vec3> transmitters,
                        std::string& path,
                        std::string& message,
                        ClutterVerdict& cache) {
    if (!config.clutter) return true;
    const std::uint64_t serial = config.clutter->serial;
    const double carrier_hz = config.waveform.value.carrier_hz;
    const double bandwidth_hz = waveform_bandwidth(config);
    const bool same_points = std::ranges::equal(cache.transmitters, transmitters);
    if (cache.valid && cache.serial == serial && cache.carrier_hz == carrier_hz &&
        cache.bandwidth_hz == bandwidth_hz && same_points) {
      path = cache.path;
      message = cache.message;
      return cache.clear;
    }
    cache.valid = false;
    const bool clear = clutter_clear_of(config, transmitters, path, message);
    cache.serial = serial;
    cache.transmitters.assign(transmitters.begin(), transmitters.end());
    cache.carrier_hz = carrier_hz;
    cache.bandwidth_hz = bandwidth_hz;
    cache.clear = clear;
    cache.path = path;
    cache.message = message;
    cache.valid = true;
    return clear;
  }
}  // namespace curf::simulator_detail
