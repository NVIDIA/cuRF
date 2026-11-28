// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host self-tests of the test references: the FFT, digamma and trigamma, the JSON reader and
// layer files, the FP64 sampling reference, the point-pattern and correlogram statistics, the
// distance transform, the union crown cover, and a random-phase negative control of the
// elevation amplitude statistic. No plug-in and no GPU.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <numbers>
#include <string>
#include <vector>

#include "check_log.hpp"
#include "elevation_reference.hpp"
#include "host_numerics.hpp"
#include "layer_files.hpp"
#include "layer_reference.hpp"
#include "point_patterns.hpp"
#include "terrain_spectrum.hpp"

namespace {

  using namespace terrain_test;

  // ======================================================================================
  // fft_matches_dft: the shared FP64 host FFT against a direct FP64 DFT; inverse round trip
  // ======================================================================================

  int fft_matches_dft() {
    CheckLog log("terrain.reference.fft_matches_dft");
    SplitMix64 numbers(1);
    using curf::internal::FftDirection;
    for (const int n : {1, 2, 3, 12, 30, 64, 125, 2000}) {
      std::vector<Complex> input(static_cast<std::size_t>(n));
      double norm = 0.0;
      for (Complex& value : input) {
        value = {numbers.normal(), numbers.normal()};
        norm += std::norm(value);
      }
      for (const FftDirection direction : {FftDirection::forward, FftDirection::inverse}) {
        const double sign = direction == FftDirection::forward ? -1.0 : 1.0;
        std::vector<Complex> output = input;
        curf::internal::fft(output, direction);
        double worst = 0.0;
        const int checked = std::min(n, 40);
        for (int k = 0; k < checked; ++k) {
          const int bin = (k * 37) % n;
          Complex direct(0.0, 0.0);
          for (int j = 0; j < n; ++j) {
            const auto product = (static_cast<long long>(bin) * j) % n;
            const double phase = sign * kTwoPi * static_cast<double>(product) / n;
            direct +=
                input[static_cast<std::size_t>(j)] * Complex(std::cos(phase), std::sin(phase));
          }
          worst = std::max(worst, std::abs(output[static_cast<std::size_t>(bin)] - direct));
        }
        const std::string name = direction == FftDirection::forward ? "forward" : "inverse";
        log.at_most("N " + std::to_string(n) + ": max |" + name + " FFT - DFT| / ||x||",
                    worst / std::sqrt(norm),
                    1e-12);
      }
      std::vector<Complex> back = input;
      curf::internal::fft(back, FftDirection::forward);
      curf::internal::fft(back, FftDirection::inverse);
      double round_trip = 0.0;
      for (std::size_t j = 0; j < input.size(); ++j) {
        round_trip = std::max(round_trip, std::abs(back[j] / static_cast<double>(n) - input[j]));
      }
      log.at_most("N " + std::to_string(n) + ": inverse round trip", round_trip, 1e-12);
    }
    return log.finish();
  }

  // ======================================================================================
  // special_functions: digamma and trigamma at closed-form points
  // ======================================================================================

  int special_functions() {
    CheckLog log("terrain.reference.special_functions");
    const double gamma = std::numbers::egamma;
    log.near_abs("psi(1) = -gamma", digamma(1.0), -gamma, 1e-12);
    log.near_abs("psi(1/2) = -gamma - 2 ln 2",
                 digamma(0.5),
                 -gamma - 2.0 * std::numbers::ln2,
                 1e-12);
    log.near_abs("psi(10) = H_9 - gamma", digamma(10.0), 7129.0 / 2520.0 - gamma, 1e-12);
    log.near_abs("psi'(1) = pi^2 / 6", trigamma(1.0), kPi * kPi / 6.0, 1e-12);
    log.near_abs("psi'(1/2) = pi^2 / 2", trigamma(0.5), kPi * kPi / 2.0, 1e-12);
    log.near_rel("psi'(1000) ~ 1/1000 + 1/(2 1000^2)",
                 trigamma(1000.0),
                 1e-3 + 0.5e-6 + 1.0 / 6e9,
                 1e-12);
    return log.finish();
  }

  // ======================================================================================
  // layer_files: JSON reading and writing, a crafted directory read back
  // ======================================================================================

  int layer_files() {
    CheckLog log("terrain.reference.layer_files");
    const std::string text =
        "{\"format\": \"curf.terrain.layers\", \"version\": 1, \"a\": [1, -2.5e-3, true, null, "
        "\"x\\\"y\"],"
        " \"generator\": {\"seed\": 18446744073709551557}}";
    Json value;
    std::string error;
    JsonReader reader(text);
    if (!log.is_true("parse", reader.parse(value, error), error)) {
      return log.finish();
    }
    const Json* array = value.find("a");
    log.is_true("array items",
                array != nullptr && array->items.size() == 5 && array->items[1].number == -2.5e-3 &&
                    array->items[2].boolean && array->items[3].is(Json::Kind::null) &&
                    array->items[4].text == "x\"y");
    std::uint64_t seed = 0;
    log.is_true(
        "64-bit seed read exactly",
        value.find("generator")->find("seed")->as_u64(seed) && seed == 18446744073709551557ULL);
    Json again;
    JsonReader rereader(json_text(value));
    log.is_true("write and read back",
                rereader.parse(again, error) && json_equal(value, again),
                error);
    JsonReader bad("{\"a\": [1, 2}");
    Json ignored;
    log.is_true("malformed JSON refused", !bad.parse(ignored, error));

    CraftedDirectory crafted;
    crafted.grid = {-10.0, 20.0, 0.5, 6, 4};
    std::vector<float> elevation(24);
    for (std::size_t k = 0; k < elevation.size(); ++k) {
      elevation[k] = static_cast<float>(k) * 0.25F;
    }
    crafted.layers.push_back({"elevation", "f32", "m", bytes_of(elevation)});
    crafted.layers.push_back({"land_cover", "u8", "class", std::vector<std::uint8_t>(24, kCrop)});
    std::vector<float> gain(24);
    for (std::size_t k = 0; k < gain.size(); ++k) {
      gain[k] = 0.5F + static_cast<float>(k) * 0.125F;
    }
    crafted.layers.push_back({"canopy_gain", "f32", "1", bytes_of(gain)});
    const std::filesystem::path directory =
        std::filesystem::current_path() / "terrain_test_output" / "reference_layer_files";
    std::filesystem::remove_all(directory);
    HostLayers layers;
    if (log.is_true("write a crafted directory", write_crafted(directory, crafted)) &&
        read_layers(log, directory, layers)) {
      log.is_true("grid read back",
                  layers.grid().x0 == -10.0 && layers.grid().y0 == 20.0 &&
                      layers.grid().spacing == 0.5 && layers.grid().nx == 6 &&
                      layers.grid().ny == 4);
      same_bits(log, "elevation read back", layers.layer("elevation"), elevation);
      log.is_true("land cover read back", layers.classes() == std::vector<std::uint8_t>(24, kCrop));
      same_bits(log, "canopy_gain read back", layers.layer("canopy_gain"), gain);
    }
    std::filesystem::remove_all(directory);
    return log.finish();
  }

  // ======================================================================================
  // sampling_reference: the FP64 reference on crafted layers (plane exact, nearest cells,
  // canopy rule, outside NaN)
  // ======================================================================================

  int sampling_reference() {
    CheckLog log("terrain.reference.sampling_reference");
    HostLayers layers;
    layers.manifest.grid = {-20.0, 10.0, 0.5, 40, 30};
    const LayerGrid& grid = layers.manifest.grid;
    const double a = 0.25;
    const double b = -0.5;
    std::vector<float> elevation(grid.cells());
    std::vector<float> top(grid.cells(), 0.0F);
    std::vector<std::uint8_t> classes(grid.cells(), kGrass);
    std::vector<std::uint8_t> templates(grid.cells(), kNoTemplate);
    for (int j = 0; j < grid.ny; ++j) {
      for (int i = 0; i < grid.nx; ++i) {
        const double x = grid.x0 + (i + 0.5) * grid.spacing;
        const double y = grid.y0 + (j + 0.5) * grid.spacing;
        elevation[cell_index(grid, i, j)] =
            static_cast<float>(a * x + b * y);  // binary a, b, x, y: exact in FP32
        classes[cell_index(grid, i, j)] = static_cast<std::uint8_t>((i + 3 * j) % kClassCount);
        if (i >= 20) {
          templates[cell_index(grid, i, j)] = kBroadleaf;
          top[cell_index(grid, i, j)] = static_cast<float>(10 + i);
        }
      }
    }
    layers.f32["elevation"] = elevation;
    layers.f32["canopy_top"] = top;
    layers.f32["canopy_base"] = std::vector<float>(grid.cells(), 0.0F);
    layers.f32["canopy_density"] = std::vector<float>(grid.cells(), 0.0F);
    layers.u8["land_cover"] = classes;
    layers.u8["canopy_template"] = templates;
    SplitMix64 numbers(2);
    std::int64_t plane_errors = 0;
    std::int64_t slope_errors = 0;
    std::int64_t class_errors = 0;
    for (int k = 0; k < 2000; ++k) {
      const double x = grid.x0 + numbers.uniform() * grid.nx * grid.spacing;
      const double y = grid.y0 + numbers.uniform() * grid.ny * grid.spacing;
      const std::vector<Expected> row =
          expected_row(layers, kBitElevation | kBitSlope | kBitLandCover, x, y);
      // Inside the cell-center rectangle bilinear is exact on a plane; in the half-cell border band
      // the edge value is extended, i.e. the plane at the clamped position.
      const double xc =
          std::clamp(x, grid.x0 + 0.5 * grid.spacing, grid.x0 + (grid.nx - 0.5) * grid.spacing);
      const double yc =
          std::clamp(y, grid.y0 + 0.5 * grid.spacing, grid.y0 + (grid.ny - 0.5) * grid.spacing);
      plane_errors += std::abs(row[0].value - (a * xc + b * yc)) <= 1e-12 ? 0 : 1;
      slope_errors +=
          std::abs(row[1].value - a) <= 1e-12 && std::abs(row[2].value - b) <= 1e-12 ? 0 : 1;
      const int i =
          std::min(static_cast<int>(std::floor((x - grid.x0) / grid.spacing)), grid.nx - 1);
      const int j =
          std::min(static_cast<int>(std::floor((y - grid.y0) / grid.spacing)), grid.ny - 1);
      class_errors += row[3].value == static_cast<double>((i + 3 * j) % kClassCount) ? 0 : 1;
    }
    log.equal(
        "bilinear elevation of a plane differs from the plane (edge-extended in the border band)",
        plane_errors,
        0);
    log.equal("central-difference slope of a plane differs from (a, b) (incl. one-sided border)",
              slope_errors,
              0);
    log.equal("nearest land-cover cell wrong", class_errors, 0);
    // Canopy: a stencil across the template edge (i 19 | 20) takes the nearest cell; inside one
    // template it is bilinear.
    const double y_mid = grid.y0 + 10.25 * grid.spacing;
    const std::vector<Expected> edge =
        expected_row(layers, kBitCanopy, grid.x0 + 20.2 * grid.spacing, y_mid);
    log.is_true("mixed stencil: canopy top of the nearest cell (i 20), exact",
                edge[0].exact && edge[0].value == 30.0);
    const std::vector<Expected> inside =
        expected_row(layers, kBitCanopy, grid.x0 + 25.75 * grid.spacing, y_mid);
    log.near_abs("one-template stencil: bilinear canopy top", inside[0].value, 35.25, 1e-12);
    log.is_true(
        "template column -1 where none, id where present",
        expected_row(layers, kBitCanopy, grid.x0 + 3.3 * grid.spacing, y_mid)[3].value == -1.0 &&
            inside[3].value == 0.0);
    const std::vector<Expected> outside =
        expected_row(layers, kBitElevation | kBitCanopy, grid.x0 - 0.01, y_mid);
    log.is_true("outside the rectangle: every column NaN",
                std::all_of(outside.begin(), outside.end(), [](const Expected& e) {
                  return std::isnan(e.value);
                }));
    log.equal("K of every field", terrain_columns(kTerrainFields), 12);
    log.equal("first canopy column with every field",
              terrain_column_of(kTerrainFields, kBitCanopy),
              5);
    return log.finish();
  }

  // ======================================================================================
  // point_patterns: the CSR envelope test keeps its size on CSR and flags a Thomas process
  // ======================================================================================

  int point_patterns() {
    CheckLog log("terrain.reference.point_patterns");
    const LayerGrid grid{0.0, 0.0, 1.0, 512, 512};
    std::vector<std::size_t> window;
    for (std::size_t cell = 0; cell < grid.cells(); ++cell) {
      if (static_cast<int>(cell % grid.nx) < 340) {
        window.push_back(cell);
      }
    }
    std::vector<double> radii;
    for (int r = 1; r <= 60; ++r) {
      radii.push_back(r);
    }
    SplitMix64 numbers(3);
    int csr_flagged = 0;
    for (int replicate = 0; replicate < 20; ++replicate) {
      const std::vector<Point> points = csr_on_cells(grid, window, 200, numbers);
      csr_flagged +=
          clustering_test(points, grid, window, radii, 199, 100 + replicate).exceeding == 0 ? 1 : 0;
    }
    log.at_most("CSR patterns flagged as clustered (20 replicates, rate 1/200 each)",
                csr_flagged,
                2.0);
    int thomas_flagged = 0;
    for (int replicate = 0; replicate < 10; ++replicate) {
      const std::vector<Point> points = thomas_on_cells(grid, window, 40, 5.0, 5.0, numbers);
      thomas_flagged +=
          clustering_test(points, grid, window, radii, 199, 200 + replicate).exceeding == 0 ? 1 : 0;
    }
    log.equal("Thomas patterns (40 parents, 5 children, sigma 5 m) flagged", thomas_flagged, 10);
    // Nearest neighbors against brute force.
    const std::vector<Point> points = csr_on_cells(grid, window, 500, numbers);
    NeighborGrid neighbors(points, 8.0);
    std::int64_t wrong = 0;
    for (std::size_t i = 0; i < points.size(); ++i) {
      double best = std::numeric_limits<double>::infinity();
      for (std::size_t j = 0; j < points.size(); ++j) {
        if (j != i) {
          best = std::min(best, distance(points[i], points[j]));
        }
      }
      const auto [index, d] = neighbors.nearest(i, 200.0);
      wrong += index < points.size() && d == best ? 0 : 1;
    }
    log.equal("nearest neighbors differing from brute force", wrong, 0);
    return log.finish();
  }

  // ======================================================================================
  // correlogram: a Gaussian field with a known 1/e distance, and the permutation null
  // ======================================================================================

  int correlogram() {
    CheckLog log("terrain.reference.correlogram");
    const double length = 40.0;
    const HeightGrid grid{512, 512, 1.0};
    // Covariance exp(-d^2 / l^2) has the PSD exp(-k^2 l^2 / 4): 1/e distance l.
    const Psd psd = [length](double k) { return std::exp(-0.25 * k * k * length * length); };
    SplitMix64 numbers(4);
    for (int replicate = 0; replicate < 3; ++replicate) {
      const std::vector<double> field = synthesize_height(grid, psd, 1.0, 400 + replicate);
      std::vector<Point> points;
      std::vector<double> values;
      for (int k = 0; k < 3000; ++k) {
        const int i = static_cast<int>(numbers.below(512));
        const int j = static_cast<int>(numbers.below(512));
        points.push_back({i + 0.5, j + 0.5});
        values.push_back(field[static_cast<std::size_t>(j) * 512 + i]);
      }
      const double mean = mean_of(values);
      const double sd = sd_of(values);
      for (double& value : values) {
        value = (value - mean) / sd;
      }
      const Correlogram result =
          moran_correlogram(points, values, length / 4.0, 16, 199, 500 + replicate);
      const std::string label = " (replicate " + std::to_string(replicate) + ")";
      log.at_least("first bin above every permutation" + label,
                   result.correlation[0],
                   std::nextafter(result.first_bin_null_max, 1e300));
      log.within("1/e distance (m)" + label,
                 one_over_e_distance(result),
                 0.5 * length,
                 2.0 * length);
    }
    int iid_flagged = 0;
    for (int replicate = 0; replicate < 10; ++replicate) {
      std::vector<Point> points;
      std::vector<double> values;
      for (int k = 0; k < 2000; ++k) {
        points.push_back({numbers.uniform() * 512.0, numbers.uniform() * 512.0});
        values.push_back(numbers.normal());
      }
      const Correlogram result =
          moran_correlogram(points, values, length / 4.0, 16, 199, 600 + replicate);
      iid_flagged += result.correlation[0] > result.first_bin_null_max ? 1 : 0;
    }
    log.at_most("independent heights flagged as correlated (10 replicates, rate 1/200 each)",
                iid_flagged,
                1.0);
    return log.finish();
  }

  // ======================================================================================
  // distance_and_cover: the exact distance transform and the union crown cover
  // ======================================================================================

  int distance_and_cover() {
    CheckLog log("terrain.reference.distance_and_cover");
    const LayerGrid grid{0.0, 0.0, 0.5, 40, 30};
    std::vector<char> source(grid.cells(), 0);
    SplitMix64 numbers(5);
    for (int k = 0; k < 12; ++k) {
      source[numbers.below(grid.cells())] = 1;
    }
    const std::vector<double> transform = distance_transform(grid, source);
    double worst = 0.0;
    for (int j = 0; j < grid.ny; ++j) {
      for (int i = 0; i < grid.nx; ++i) {
        double best = std::numeric_limits<double>::infinity();
        for (int q = 0; q < grid.ny; ++q) {
          for (int p = 0; p < grid.nx; ++p) {
            if (source[cell_index(grid, p, q)] != 0) {
              best = std::min(best, std::hypot(p - i, q - j) * grid.spacing);
            }
          }
        }
        worst = std::max(worst, std::abs(transform[cell_index(grid, i, j)] - best));
      }
    }
    log.at_most("distance transform vs brute force (m)", worst, 1e-12);

    const LayerGrid fine{-10.0, -10.0, 0.5, 40, 40};
    const auto area_of = [&](const std::vector<Footprint>& crowns) {
      double area = 0.0;
      for (const double cover : union_cover(fine, crowns)) {
        area += cover * fine.spacing * fine.spacing;
      }
      return area;
    };
    const Footprint ellipse{0.3, -0.7, 3.0, 2.0, 0.3, false};
    log.near_rel("ellipse a 3, b 2: union area vs pi a b", area_of({ellipse}), kPi * 6.0, 0.02);
    log.near_rel("the same ellipse twice: union area unchanged",
                 area_of({ellipse, ellipse}),
                 area_of({ellipse}),
                 1e-15);
    const Footprint rectangle{1.0, 2.0, 4.0, 1.0, 0.7, true};
    log.near_rel("hedgerow rectangle 8 x 2: union area vs 4 a b", area_of({rectangle}), 16.0, 0.02);
    return log.finish();
  }

  // ======================================================================================
  // elevation_random_phase: negative control of the amplitude statistic that
  // terrain.elevation.* applies. Random phases with constant amplitudes on the flat style's grid
  // and spectrum must fail it.
  // ======================================================================================

  int elevation_random_phase() {
    const StylePreset& style = kStylePresets[0];
    CheckLog log("terrain.reference.elevation_random_phase");
    const HeightGrid grid{kElevationGridN, kElevationGridN, kElevationGridSpacing_m};
    const Psd psd = rolloff_power_law(style.beta, style.rolloff_length_m);
    const std::vector<double> phases = synthesize_height(grid, psd, style.range_m, 99, true);
    const AmplitudeStatistic amplitude = amplitude_statistic(periodogram(grid, phases, psd, false));
    log.at_least("|c - 1| of a random-phase field (must fail the amplitude check)",
                 std::abs(amplitude.c - 1.0),
                 10.0 * 3.0 * amplitude.standard_error);
    return log.finish();
  }

  struct NamedHostCheck {
    const char* name;
    int (*run)();
  };

}  // namespace

int main(int argc, char** argv) {
  static const std::array<NamedHostCheck, 8> checks{{
      {"fft_matches_dft", fft_matches_dft},
      {"special_functions", special_functions},
      {"layer_files", layer_files},
      {"sampling_reference", sampling_reference},
      {"point_patterns", point_patterns},
      {"correlogram", correlogram},
      {"distance_and_cover", distance_and_cover},
      {"elevation_random_phase", elevation_random_phase},
  }};
  if (argc < 2) {
    std::cerr << "usage: " << argv[0] << " <check>\n";
    return 2;
  }
  for (const NamedHostCheck& check : checks) {
    if (std::string(argv[1]) == check.name) {
      return check.run();
    }
  }
  std::cerr << "unknown check " << argv[1] << '\n';
  return 2;
}
