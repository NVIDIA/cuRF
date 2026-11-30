// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_EXAMPLES_IMAGE_FORMATION_CPP_CONFIG_HPP_
#define CURF_EXAMPLES_IMAGE_FORMATION_CPP_CONFIG_HPP_

#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>  // NOLINT(build/c++17): standalone C++20 application.
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

#include "curf/features.h"
#include "curf/signal/sar.h"

namespace image_formation {
  struct BackendChoice {
    curf_backprojection_backend selector;
    std::string_view id;
  };

  constexpr std::array backend_choices{
      BackendChoice{CURF_BACKPROJECTION_DIRECT_FP64, "direct_fp64"},
      BackendChoice{CURF_BACKPROJECTION_BLOCK_TAYLOR_FAST, "block_taylor_fast"},
      BackendChoice{CURF_BACKPROJECTION_BLOCK_TAYLOR_EXPANDED_FUSED,
                    "block_taylor_expanded_fused"},
      BackendChoice{CURF_BACKPROJECTION_BLOCK_TAYLOR_EXPANDED_FUSED_PHASE_LUT_VECTORIZED,
                    "block_taylor_expanded_fused_phase_lut_vectorized"},
  };

  inline std::string_view backend_id(curf_backprojection_backend selector) {
    for (const auto& backend : backend_choices) {
      if (backend.selector == selector) return backend.id;
    }
    return {};
  }

  /// @brief Application choices for one bounded aperture and one WGS84 product image.
  struct Config {
    std::filesystem::path input, output = "image";
    std::int64_t channel = 0, first = -1, pulses = 512, size = 256, auxiliary_rows = 128;
    int iterations = 8, scatterers = 16;
    curf_backprojection_backend backend = CURF_BACKPROJECTION_BLOCK_TAYLOR_FAST;
    curf_backprojection_model model = CURF_BACKPROJECTION_EFFECTIVE_CENTER;
    double spacing_m = 1;
    std::optional<double> height_m;  ///< Constant ellipsoidal height override; default SRP height.
    std::optional<double> row_spacing_m, column_spacing_m;
    std::optional<std::int64_t> rows, columns;
    bool sicd = false;
    bool overwrite = false;

    std::int64_t image_rows() const noexcept { return rows.value_or(size); }
    std::int64_t image_columns() const noexcept { return columns.value_or(size); }
    bool help = false;
  };

  /// @brief Keep the complete executable interface beside the parser used by installed consumers.
  inline void usage(std::ostream& output, bool autofocus) {
    output << "Usage: " << (autofocus ? "curf_image_autofocus" : "curf_image_formation")
           << " --input COLLECTION.cphd [options]\n"
              "  --output PREFIX         Write PREFIX.npy, PREFIX.pgm and PREFIX.json (image)\n"
              "  --channel N             CPHD channel index (0)\n"
              "  --first N               First pulse (default: centre the selected aperture)\n"
              "  --pulses N              Selected pulse count, 32..2048 (512)\n"
              "  --size N                Square output side, 16..1024 pixels (256)\n"
              "  --spacing METRES        Positive output pixel spacing (1)\n"
              "  --height METRES         Constant WGS84 ellipsoidal height (SRP height)\n"
              "  --help                  Show this description\n";
    if (autofocus) {
      output
          << "  --auxiliary-rows N      Polar estimation rows, 32..512 (128)\n"
             "  --iterations N          Maximum PGA iterations, 1..32 (8)\n"
             "  --scatterers N          PGA selected-row limit (16)\n"
             "  --backend ID            Both passes: block_taylor_fast (default) or direct_fp64\n";
    } else {
      output << "  --output-format FORMAT  npy (default) or sicd (requires SICD support)\n"
                "  --rows N                Output rows (defaults to --size)\n"
                "  --columns N             Output columns (defaults to --size)\n"
                "  --overwrite             Replace an existing SICD after successful write\n"
                "  --row-spacing METRES    SICD row spacing (defaults to --spacing)\n"
                "  --column-spacing METRES SICD column spacing (defaults to --spacing)\n"
                "  --propagation MODEL     effective_center (default) or explicit_tx_rx\n"
                "  --backend ID            block_taylor_fast (midpoint default) or direct_fp64\n"
                "                          Explicit Tx/Rx uses direct_fp64\n";
#if CURF_HAS_EXPERIMENTAL_BACKPROJECTION
      output << "  Experimental midpoint backends: block_taylor_expanded_fused and\n"
                "  block_taylor_expanded_fused_phase_lut_vectorized\n";
#endif
    }
  }

  /// @brief Parse complete finite numeric values without accepting suffixes or implicit defaults.
  template <typename T>
  T number(std::string_view text) {
    T value{};
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc() || result.ptr != text.data() + text.size())
      throw std::invalid_argument("Invalid numeric option: " + std::string(text));
    return value;
  }

  inline curf_backprojection_backend parse_backend(std::string_view value) {
    for (const auto& backend : backend_choices) {
      if (backend.id == value) return backend.selector;
    }
    throw std::invalid_argument("Unknown backend ID: " + std::string(value));
  }

  /// @brief Validate sizes before reading payloads or allocating GPU storage.
  inline Config parse(int argc, char** argv, bool autofocus) {
    Config config;
    bool backend_selected = false;
    for (int i = 1; i < argc; ++i) {
      const std::string_view key(argv[i]);
      if (key == "--help") {
        config.help = true;
        return config;
      }
      if (!autofocus && key == "--overwrite") {
        config.overwrite = true;
        continue;
      }
      if (++i == argc) throw std::invalid_argument("Missing value for " + std::string(key));
      const std::string_view value(argv[i]);
      if (key == "--input")
        config.input = value;
      else if (key == "--output")
        config.output = value;
      else if (!autofocus && key == "--output-format") {
        if (value != "npy" && value != "sicd")
          throw std::invalid_argument("Unknown output format: " + std::string(value));
        config.sicd = value == "sicd";
      } else if (key == "--channel")
        config.channel = number<std::int64_t>(value);
      else if (key == "--first")
        config.first = number<std::int64_t>(value);
      else if (key == "--pulses")
        config.pulses = number<std::int64_t>(value);
      else if (key == "--size")
        config.size = number<std::int64_t>(value);
      else if (!autofocus && key == "--rows")
        config.rows = number<std::int64_t>(value);
      else if (!autofocus && key == "--columns")
        config.columns = number<std::int64_t>(value);
      else if (key == "--spacing")
        config.spacing_m = number<double>(value);
      else if (!autofocus && key == "--row-spacing")
        config.row_spacing_m = number<double>(value);
      else if (!autofocus && key == "--column-spacing")
        config.column_spacing_m = number<double>(value);
      else if (key == "--height")
        config.height_m = number<double>(value);
      else if (autofocus && key == "--auxiliary-rows")
        config.auxiliary_rows = number<std::int64_t>(value);
      else if (autofocus && key == "--iterations")
        config.iterations = number<int>(value);
      else if (autofocus && key == "--scatterers")
        config.scatterers = number<int>(value);
      else if (key == "--backend") {
        config.backend = parse_backend(value);
        backend_selected = true;
      } else if (!autofocus && key == "--propagation") {
        if (value == "explicit_tx_rx")
          config.model = CURF_BACKPROJECTION_EXPLICIT_TX_RX;
        else if (value == "effective_center")
          config.model = CURF_BACKPROJECTION_EFFECTIVE_CENTER;
        else
          throw std::invalid_argument("Unknown propagation model: " + std::string(value));
      } else
        throw std::invalid_argument("Unknown option: " + std::string(key));
    }
    const auto valid_spacing = [](const std::optional<double>& value) {
      return !value || (std::isfinite(*value) && *value > 0 && *value <= 10000);
    };
    if (!config.sicd && (config.row_spacing_m || config.column_spacing_m))
      throw std::invalid_argument("Separate row and column spacings require SICD output");
    if (!valid_spacing(config.row_spacing_m) || !valid_spacing(config.column_spacing_m))
      throw std::invalid_argument("Row and column spacings must be finite and in (0, 10000] m");
    if (!config.sicd && config.overwrite)
      throw std::invalid_argument("--overwrite requires SICD output");
    if (config.sicd && !CURF_HAS_SICD)
      throw std::invalid_argument("SICD output requires a build with CURF_BUILD_SICD=ON");
    if (config.model == CURF_BACKPROJECTION_EXPLICIT_TX_RX) {
      if (!backend_selected) config.backend = CURF_BACKPROJECTION_DIRECT_FP64;
      if (config.backend != CURF_BACKPROJECTION_DIRECT_FP64)
        throw std::invalid_argument("Explicit Tx/Rx product formation requires direct_fp64");
    }
    if ((autofocus || !CURF_HAS_EXPERIMENTAL_BACKPROJECTION) &&
        config.backend != CURF_BACKPROJECTION_BLOCK_TAYLOR_FAST &&
        config.backend != CURF_BACKPROJECTION_DIRECT_FP64)
      throw std::invalid_argument("Experimental backend is unavailable in this example");
    if (config.input.empty() || config.output.empty() || config.channel < 0 || config.first < -1 ||
        config.pulses < 32 || config.pulses > 2048 || config.size < 16 || config.size > 1024 ||
        config.image_rows() < 16 || config.image_rows() > 1024 || config.image_columns() < 16 ||
        config.image_columns() > 1024 || config.auxiliary_rows < 32 ||
        config.auxiliary_rows > 512 || config.iterations < 1 || config.iterations > 32 ||
        config.scatterers < 1 || config.scatterers > config.auxiliary_rows ||
        !std::isfinite(config.spacing_m) || config.spacing_m <= 0 || config.spacing_m > 10000 ||
        (config.height_m &&
         (!std::isfinite(*config.height_m) || std::abs(*config.height_m) > 100000)) ||
        backend_id(config.backend).empty())
      throw std::invalid_argument("Invalid selection; use --help for supported options");
    return config;
  }
}  // namespace image_formation

#endif  // CURF_EXAMPLES_IMAGE_FORMATION_CPP_CONFIG_HPP_
