// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <complex>
#include <cstdio>
#include <limits>
#include <numeric>
#include <string_view>
#include <thread>
#include <vector>

#include "curf/io/packed_iq.hpp"
#include "curf/signal/cfar.hpp"
#include "curf/signal/grouping.hpp"
#include "sar_test_support.hpp"

namespace {
  using namespace curf::signal;
  using namespace curf_test;
  using Index = std::int64_t;
  constexpr DLDevice managed{kDLCUDAManaged, 0};

  template <typename T, typename... Dimensions>
  auto view(Buffer<T>& buffer, Dimensions... shape) {
    return curf::make_tensor_descriptor(
        buffer.data,
        std::array<Index, sizeof...(shape)>{static_cast<Index>(shape)...},
        managed);
  }

  template <typename T>
  void near(T actual, double expected, const char* message) {
    const double scale = std::max(1., std::abs(expected));
    require(std::abs(actual - expected) <= 4e-6 * scale, message);
  }

  void budget_and_requirements() {
    const CfarStencil spec{CURF_CFAR_GO, 2, CURF_CFAR_CLIPPED, {5, 6}, {0, 0}, {1, 1}, 0};
    const auto plan = plan_cfar_calibration(spec, 1e-4);
    require(plan.geometries == 4 && plan.coefficients == 9, "clipped calibration pattern count");
    require(plan.coverage >= .95 && plan.trials_per_geometry >= 3800000 &&
                plan.trials_per_geometry < 4000000 &&
                plan.total_trials == 4 * plan.trials_per_geometry,
            "automatic trial count and coverage");
    const auto override =
        plan_cfar_calibration(spec, 1e-4, {.independent_looks = 2, .trials = 100, .seed = 23});
    require(override.trials_per_geometry == 100 && override.tail_rank == 1 && override.seed == 23 &&
                override.coverage < .95 &&
                override.warnings == (CURF_CFAR_LOW_TAIL | CURF_CFAR_LOW_COVERAGE),
            "exact override and coverage flags");

    std::array<Index, 3> shape{3, 10, 2};
    const DLTensor metadata{nullptr, managed, 3, {kDLFloat, 32, 1}, shape.data(), nullptr, 0};
    const auto result = cfar_requirements<float>(metadata, 1, 1, 4);
    require(result.grid.shape == std::vector<Index>({3, 10, 2}) &&
                result.coordinates.shape == std::vector<Index>({3, 2, 4, 1}) &&
                result.status.shape == std::vector<Index>({3, 2}) &&
                result.diagnostic.shape == std::vector<Index>({3, 2, 4}),
            "axis-selectable CFAR sizing");
    const auto budget =
        plan_cfar_calibration(spec, 1e-4, {.independent_looks = 2, .trials = 1000000});
    require(budget.expected_tail_events == 100 && !(budget.warnings & CURF_CFAR_LOW_TAIL),
            "one million trials at Pfa 1e-4 meet the 100-event reference");
    auto invalid = spec;
    invalid.dimensions = 1;
    invalid.boundary = CURF_CFAR_CIRCULAR;
    invalid.extent[0] = 3;
    invalid.extent[1] = invalid.training[1] = 0;
    invalid.training[0] = 2;
    curf_cfar_calibration_info sentinel{};
    sentinel.coefficients = 12345;
    require(curf_cfar_plan(&invalid, 1, .001, .1, .95, 0, 123, &sentinel, nullptr) ==
                    CURF_ERROR_INVALID_ARGUMENT &&
                sentinel.coefficients == 12345,
            "circular repeated cells rejected without changing output");
  }

  void mapping_requirements() {
    std::array<Index, 2> indices_shape{3, 4};
    std::array<Index, 2> axis_shape{3, 10};
    const DLTensor indices{nullptr, managed, 2, {kDLInt, 64, 1}, indices_shape.data(), nullptr, 0};
    DLTensor axis{nullptr, managed, 2, {kDLFloat, 32, 1}, axis_shape.data(), nullptr, 0};
    const auto check_shapes = [&] {
      const auto result = detection_mapping_requirements<float>(indices, axis);
      require(result.output.shape == std::vector<Index>({3, 4}) && result.validation_status &&
                  result.validation_status->shape == std::vector<Index>({3}),
              "coordinate lookup size matches index rows and batch");
    };
    check_shapes();
    axis.ndim = 1;
    axis.shape = &axis_shape[1];
    check_shapes();

    curf_processing_requirements result{};
    result.output.ndim = 99;
    std::array<Index, 2> sizes{-1, -1};
    const auto check_rejected = [&] {
      require(curf_detection_mapping_requirements(&indices,
                                                  &axis,
                                                  &result,
                                                  sizes.data(),
                                                  sizes.size(),
                                                  nullptr) == CURF_ERROR_INVALID_ARGUMENT &&
                  result.output.ndim == 99 && sizes == std::array<Index, 2>{-1, -1},
              "invalid coordinate lookup metadata leaves requirements untouched");
    };
    axis.ndim = 0;
    check_rejected();
    axis.ndim = 2;
    axis.shape = axis_shape.data();
    axis_shape[0] = 2;
    check_rejected();
    std::array<Index, 3> wrong_rank{3, 2, 10};
    axis.ndim = 3;
    axis.shape = wrong_rank.data();
    check_rejected();
  }

  double statistic(const CfarStencil& spec, const std::vector<double>& data, int cy, int cx) {
    const int ny = static_cast<int>(spec.extent[0]);
    const int nx = spec.dimensions == 2 ? static_cast<int>(spec.extent[1]) : 1;
    const int hy = static_cast<int>(spec.guard[0] + spec.training[0]);
    const int hx = static_cast<int>(spec.guard[1] + spec.training[1]);
    std::vector<double> samples;
    std::array<std::vector<double>, 4> axes;
    for (int y = cy - hy; y <= cy + hy; ++y) {
      for (int x = cx - hx; x <= cx + hx; ++x) {
        if (std::abs(y - cy) <= spec.guard[0] && std::abs(x - cx) <= spec.guard[1]) continue;
        if (x < 0 || x >= nx) continue;
        if ((y < 0 || y >= ny) && spec.boundary == CURF_CFAR_CLIPPED) continue;
        const double value = data[((y + ny) % ny) * nx + x];
        samples.push_back(value);
        if (y < cy) axes[0].push_back(value);
        if (y > cy) axes[1].push_back(value);
        if (x < cx) axes[2].push_back(value);
        if (x > cx) axes[3].push_back(value);
      }
    }
    if (samples.empty()) return std::numeric_limits<double>::quiet_NaN();
    const auto mean = [](const auto& power) {
      return std::accumulate(power.begin(), power.end(), 0.) / power.size();
    };
    if (spec.method == CURF_CFAR_CA) return mean(samples);
    if (spec.method == CURF_CFAR_OS) {
      std::sort(samples.begin(), samples.end());
      return samples[std::min<std::size_t>(spec.os_rank, samples.size() - 1)];
    }
    std::vector<double> means;
    for (const auto& side : axes)
      if (!side.empty()) means.push_back(mean(side));
    if (spec.method == CURF_CFAR_GO) return *std::max_element(means.begin(), means.end());
    return *std::min_element(means.begin(), means.end());
  }

  template <typename T>
  void check_stencil(CfarStencil spec, cudaStream_t stream) {
    const Index ny = spec.extent[0];
    const Index nx = spec.dimensions == 2 ? spec.extent[1] : 1;
    Buffer<T> power(ny * nx + 1), thresholds(ny * nx), noise(ny * nx);
    Buffer<std::uint32_t> flags(ny * nx);
    std::vector<double> data(ny * nx);
    for (std::size_t i = 0; i < data.size(); ++i)
      data[i] = static_cast<double>(((i + 3) * (i + 5)) % 43 + 1);
    // Transposed physical storage with an offset for the 2D fixture.
    for (Index y = 0; y < ny; ++y)
      for (Index x = 0; x < nx; ++x) power[x * ny + y + 1] = static_cast<T>(data[y * nx + x]);

    std::array<Index, 2> shape{ny, nx}, strides{1, ny};
    const int rank = static_cast<int>(spec.dimensions);
    const DLTensor input{power.data,
                         managed,
                         rank,
                         {kDLFloat, static_cast<std::uint8_t>(8 * sizeof(T)), 1},
                         shape.data(),
                         strides.data(),
                         sizeof(T)};
    auto threshold = view(thresholds, ny, nx);
    auto local = view(noise, ny, nx);
    auto status = view(flags, ny, nx);
    DLTensor tv = threshold.dl_tensor(), nv = local.dl_tensor(), sv = status.dl_tensor();
    tv.ndim = nv.ndim = sv.ndim = rank;
    const auto info = plan_cfar_calibration(spec, 0.02);
    const std::vector<double> coefficients(info.coefficients, 1.5);
    const auto calibration =
        CfarCalibration::import(spec, coefficients, 1, CfarTableFormat::native, stream);
    require(std::isnan(calibration.info().pfa), "import Pfa remains unknown");
    cfar<T>(input,
            calibration,
            {.thresholds = tv, .noise = nv, .cell_status = sv},
            {.axis = rank == 1 ? 0 : -1},
            stream);
    check(cudaStreamSynchronize(stream));
    for (int y = 0; y < ny; ++y) {
      for (int x = 0; x < nx; ++x) {
        const auto local = statistic(spec, data, y, x);
        const auto i = y * nx + x;
        if (std::isnan(local)) {
          require(flags[i] == CURF_CFAR_NO_REFERENCES && std::isnan(thresholds[i]),
                  "unavailable reference diagnostic");
        } else {
          require(flags[i] == 0, "valid stencil");
          near(noise[i], local, "independent local statistic");
          near(thresholds[i], 1.5 * local, "independent threshold");
        }
      }
    }
  }

  void stencils(cudaStream_t stream) {
    for (const auto method : {CURF_CFAR_CA, CURF_CFAR_GO, CURF_CFAR_SO, CURF_CFAR_OS}) {
      const Index rank = method == CURF_CFAR_OS ? 2 : 0;
      const CfarStencil one{method, 1, CURF_CFAR_CLIPPED, {8, 0}, {1, 0}, {2, 0}, rank};
      auto circle = one;
      circle.boundary = CURF_CFAR_CIRCULAR;
      const CfarStencil two{method, 2, CURF_CFAR_CLIPPED, {4, 5}, {1, 0}, {1, 2}, rank};
      auto thin = two;
      thin.extent[0] = 1;
      check_stencil<float>(one, stream);
      check_stencil<double>(circle, stream);
      check_stencil<double>(two, stream);
      check_stencil<float>(thin, stream);
    }
    const CfarStencil empty{CURF_CFAR_CA, 1, CURF_CFAR_CLIPPED, {1, 0}, {0, 0}, {1, 0}, 0};
    check_stencil<double>(empty, stream);
    for (const Index training : {40, 100}) {
      const auto os = make_cfar_stencil_1d(CfarMethod::os,
                                           BoundaryMode::clipped,
                                           2 * training + 5,
                                           1,
                                           training,
                                           3);
      check_stencil<double>(os, stream);
    }
  }

  void imported_calibration(cudaStream_t stream) {
    const CfarStencil grid{CURF_CFAR_GO, 2, CURF_CFAR_CLIPPED, {3, 3}, {0, 0}, {1, 1}, 0};
    const std::array compact{0., 0., 2., 3.};
    const auto imported =
        CfarCalibration::import(grid, compact, 1, CfarTableFormat::holoscan, stream);
    const auto table = imported.coefficients();
    require(table.size() == 9 && table[0] == 2 && table[1] == 2 && table[4] == 3 &&
                imported.info().method == CURF_CFAR_IMPORTED && std::isnan(imported.info().pfa),
            "compact Holoscan coefficient alias converted to native indexing");

    const CfarStencil thin{CURF_CFAR_SO, 2, CURF_CFAR_CLIPPED, {1, 5}, {0, 0}, {0, 1}, 0};
    const auto corrected =
        CfarCalibration::import(thin, std::array{0., 2.}, 1, CfarTableFormat::holoscan, stream);
    require(corrected.coefficients()[0] == 2, "corrected SO accepts a sole live axis");
    curf_cfar_calibration* rejected = nullptr;
    require(curf_cfar_import(&thin,
                             1,
                             CURF_CFAR_HOLOSCAN_LEGACY_TABLE,
                             compact.data(),
                             compact.size(),
                             stream,
                             &rejected,
                             nullptr) == CURF_ERROR_INVALID_ARGUMENT &&
                rejected == nullptr,
            "legacy SO with an absent axis is incompatible");

    const CfarStencil profile{CURF_CFAR_GO, 1, CURF_CFAR_CIRCULAR, {3, 0}, {0, 0}, {1, 0}, 0};
    const auto first =
        CfarCalibration::prepare(profile,
                                 .001,
                                 {.independent_looks = 2, .trials = 1024, .seed = 17},
                                 stream);
    const auto second =
        CfarCalibration::prepare(profile,
                                 .001,
                                 {.independent_looks = 2, .trials = 1024, .seed = 17},
                                 stream);
    require(first.coefficients()[0] == second.coefficients()[0] &&
                first.info().trials_per_geometry == 1024 && first.info().tail_rank == 1 &&
                first.info().warnings == (CURF_CFAR_LOW_TAIL | CURF_CFAR_LOW_COVERAGE),
            "overridden calibration is reproducible and carries warnings");
  }

  void compact_and_cascade(cudaStream_t stream) {
    Buffer<float> power(12), sparse_range(2), sparse_doppler(2), threshold(12);
    Buffer<Index> coords(4), count(1);
    Buffer<std::uint8_t> overflow(1);
    Buffer<std::uint32_t> flags(1);
    const std::vector<double> data{20, 1, 11, 1, 2, 9, 2, 12, 1, 1, 31, 4};
    std::copy(data.begin(), data.end(), power.data);
    const auto p = view(power, 3, 4);
    const auto c = view(coords, 2, 2);
    const auto n = view(count);
    const auto o = view(overflow);
    const auto status = view(flags);
    const auto r = view(sparse_range, 2);
    const auto d = view(sparse_doppler, 2);
    const std::array coefficients{0., 1.3, 1.3};
    const CfarStencil range_spec{CURF_CFAR_CA, 1, CURF_CFAR_CLIPPED, {4, 0}, {0, 0}, {1, 0}, 0};
    const CfarStencil doppler_spec{CURF_CFAR_CA, 1, CURF_CFAR_CIRCULAR, {3, 0}, {0, 0}, {1, 0}, 0};
    const auto range =
        CfarCalibration::import(range_spec, coefficients, 1, CfarTableFormat::native, stream);
    const auto doppler =
        CfarCalibration::import(doppler_spec, coefficients, 1, CfarTableFormat::native, stream);

    struct Candidate {
      double power, range, doppler;
      Index y, x;
    };
    std::vector<Candidate> candidates;
    for (Index y = 0; y < 3; ++y) {
      for (Index x = 0; x < 4; ++x) {
        const std::vector<double> range_values(data.begin() + 4 * y, data.begin() + 4 * y + 4);
        const std::vector<double> doppler_values{data[x], data[x + 4], data[x + 8]};
        const double rt = 1.3 * statistic(range_spec, range_values, x, 0);
        const double dt = 1.3 * statistic(doppler_spec, doppler_values, y, 0);
        if (data[4 * y + x] > std::max(rt, dt))
          candidates.push_back({data[4 * y + x], rt, dt, y, x});
      }
    }
    std::stable_sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
      return a.power > b.power;
    });
    cfar_detect_range_doppler<float>(p.dl_tensor(),
                                     range,
                                     doppler,
                                     {.coordinates = c.dl_tensor(),
                                      .written_count = n.dl_tensor(),
                                      .overflow = o.dl_tensor(),
                                      .status = status.dl_tensor(),
                                      .range_thresholds = r.dl_tensor(),
                                      .doppler_thresholds = d.dl_tensor()},
                                     {.ordering = DetectionOrdering::power_descending},
                                     stream);
    check(cudaStreamSynchronize(stream));
    require(candidates.size() > 2 && count[0] == 2 && overflow[0] == 1 &&
                flags[0] == CURF_SPARSE_INCOMPLETE,
            "cascade overflow after independent directional tests");
    for (std::size_t i = 0; i < 2; ++i) {
      require(coords[i * 2] == candidates[i].y && coords[i * 2 + 1] == candidates[i].x,
              "global sparse ordering after cascade");
      near(sparse_range[i], candidates[i].range, "range diagnostic order");
      near(sparse_doppler[i], candidates[i].doppler, "Doppler diagnostic order");
    }

    Buffer<std::uint8_t> mask(12), peaks(12);
    power[0] = 7;
    power[1] = power[2] = 5;
    mask[1] = mask[2] = 1;
    const auto m = view(mask, 3, 4);
    const auto max = view(peaks, 3, 4);
    const std::array<std::int32_t, 1> axes{1};
    const std::array<Index, 1> radii{1};
    local_maxima<float>(p.dl_tensor(), axes, radii, max.dl_tensor(), m.dl_tensor(), stream);
    check(cudaStreamSynchronize(stream));
    require(!peaks[0] && peaks[1] && !peaks[2], "candidate-only plateau tie");
    local_maxima<float>(p.dl_tensor(), axes, radii, max.dl_tensor(), {}, stream);
    check(cudaStreamSynchronize(stream));
    require(peaks[0] && !peaks[1] && !peaks[2], "full-map suppression");
    Buffer<Index> empty(0);
    const auto no_capacity = view(empty, 0, 2);
    compact_detections(m.dl_tensor(),
                       2,
                       no_capacity.dl_tensor(),
                       n.dl_tensor(),
                       o.dl_tensor(),
                       status.dl_tensor(),
                       {},
                       DetectionOrdering::scan_order,
                       PartialResults::allow_partial,
                       stream);
    check(cudaStreamSynchronize(stream));
    require(count[0] == 0 && overflow[0] == 1 && flags[0] == 0, "zero-capacity partial compaction");
  }

  void multi_tile_scan(cudaStream_t stream) {
    constexpr Index cells = 643, capacity = 198;
    Buffer<std::uint8_t> mask(2 * cells), overflow(2);
    Buffer<Index> coordinates(2 * capacity), count(2);
    Buffer<std::uint32_t> status(2);
    const auto input = view(mask, 2, cells);
    const auto output = view(coordinates, 2, capacity, 1);
    const auto n = view(count, 2);
    const auto o = view(overflow, 2);
    const auto f = view(status, 2);
    for (Index i = 0; i < cells; ++i) {
      mask[i] = i % 3 == 1;
      mask[cells + i] = i % 17 == 3;
    }
    compact_detections(input.dl_tensor(),
                       1,
                       output.dl_tensor(),
                       n.dl_tensor(),
                       o.dl_tensor(),
                       f.dl_tensor(),
                       {},
                       DetectionOrdering::scan_order,
                       PartialResults::require_complete,
                       stream);
    check(cudaStreamSynchronize(stream));
    require(count[0] == capacity && count[1] == 38 && overflow[0] && !overflow[1] &&
                status[0] == CURF_SPARSE_INCOMPLETE && !status[1],
            "scan compaction counts across tiles and batches");
    for (Index i = 0; i < capacity; ++i) {
      require(coordinates[i] == 3 * i + 1, "multi-tile scan retains logical order");
      require(coordinates[capacity + i] == (i < 38 ? 17 * i + 3 : -1),
              "each scan collection has independently initialized padding");
    }
  }

  void multi_tile_ranking(cudaStream_t stream) {
    constexpr Index cells = 3243, capacity = 257;
    Buffer<float> power(2 * cells);
    Buffer<std::uint8_t> mask(2 * cells), overflow(2);
    Buffer<Index> coordinates(2 * capacity), count(2), empty(0);
    Buffer<std::uint32_t> status(2);
    const auto input = view(mask, 2, cells);
    const auto values = view(power, 2, cells);
    const auto retained = view(coordinates, 2, capacity, 1);
    const auto no_capacity = view(empty, 2, 0, 1);
    const auto n = view(count, 2);
    const auto o = view(overflow, 2);
    const auto f = view(status, 2);

    std::array<std::vector<Index>, 2> expected;
    for (Index batch = 0; batch < 2; ++batch) {
      const Index base = batch * cells;
      for (Index cell = 0; cell < cells; ++cell) {
        power[base + cell] = cell % 5 == 0 ? -0.F : static_cast<float>(-((cell + batch) % 3));
        mask[base + cell] = batch == 0 ? cell % 4 != 0 : cell % 59 == 1;
      }
      power[base] = power[base + 1] = std::numeric_limits<float>::quiet_NaN();
      for (Index cell = 2; cell < cells; ++cell)
        if (mask[base + cell]) expected[batch].push_back(cell);
      std::stable_sort(expected[batch].begin(), expected[batch].end(), [&](Index a, Index b) {
        return power[base + a] > power[base + b];
      });
    }
    const auto compact = [&](const DLTensor& output) {
      compact_detections(input.dl_tensor(),
                         1,
                         output,
                         n.dl_tensor(),
                         o.dl_tensor(),
                         f.dl_tensor(),
                         values.dl_tensor(),
                         DetectionOrdering::power_descending,
                         PartialResults::allow_partial,
                         stream);
      check(cudaStreamSynchronize(stream));
    };
    compact(retained.dl_tensor());
    for (Index batch = 0; batch < 2; ++batch) {
      const Index eligible = static_cast<Index>(expected[batch].size());
      require(count[batch] == std::min(eligible, capacity) &&
                  overflow[batch] == (eligible > capacity) &&
                  status[batch] == CURF_SPARSE_INVALID_VALUE,
              "ranked counts and active nonfinite status across batches");
      for (Index row = 0; row < capacity; ++row) {
        require(coordinates[batch * capacity + row] == (row < eligible ? expected[batch][row] : -1),
                "ranked compaction preserves stable ties and initializes padding");
      }
    }
    compact(no_capacity.dl_tensor());
    for (Index batch = 0; batch < 2; ++batch)
      require(count[batch] == 0 && overflow[batch] && status[batch] == CURF_SPARSE_INVALID_VALUE,
              "zero-capacity ranked compaction reports eligibility and active nonfinite values");
  }

  void functional_calibration(cudaStream_t stream) {
    Buffer<float> power(12), prepared_power(12), functional_power(12);
    const auto input = view(power, 3, 4);
    const auto separate = view(prepared_power, 3, 4);
    const auto combined = view(functional_power, 3, 4);
    std::fill_n(power.data, power.size, 1.f);
    power[11] = 20.f;
    const CfarStencil range{CURF_CFAR_CA, 1, CURF_CFAR_CLIPPED, {4, 0}, {0, 0}, {1, 0}, 0};
    const CfarStencil doppler{CURF_CFAR_CA, 1, CURF_CFAR_CIRCULAR, {3, 0}, {0, 0}, {1, 0}, 0};
    const auto range_calibration = CfarCalibration::prepare(range, .3, {}, stream);
    const auto doppler_calibration = CfarCalibration::prepare(doppler, .5, {}, stream);
    cfar_thresholds<float>(input.dl_tensor(), range_calibration, separate.dl_tensor(), -1, stream);
    cfar_calibrated<float>(input.dl_tensor(),
                           range,
                           .3,
                           {.thresholds = combined.dl_tensor()},
                           {},
                           {.seed = 88},
                           stream);
    require(std::equal(prepared_power.data,
                       prepared_power.data + prepared_power.size,
                       functional_power.data),
            "functional and prepared thresholds agree");

    Buffer<Index> first(24), second(24), written(1);
    Buffer<std::uint8_t> overflow(1);
    Buffer<std::uint32_t> status(1);
    const auto first_view = view(first, 12, 2);
    const auto second_view = view(second, 12, 2);
    const auto n = view(written);
    const auto o = view(overflow);
    const auto f = view(status);
    cfar_detect_range_doppler<float>(input.dl_tensor(),
                                     range_calibration,
                                     doppler_calibration,
                                     {.coordinates = first_view.dl_tensor(),
                                      .written_count = n.dl_tensor(),
                                      .overflow = o.dl_tensor(),
                                      .status = f.dl_tensor()},
                                     {},
                                     stream);
    check(cudaStreamSynchronize(stream));
    const auto expected_count = written[0];
    cfar_detect_range_doppler<float>(input.dl_tensor(),
                                     range,
                                     doppler,
                                     .3,
                                     .5,
                                     {.coordinates = second_view.dl_tensor(),
                                      .written_count = n.dl_tensor(),
                                      .overflow = o.dl_tensor(),
                                      .status = f.dl_tensor()},
                                     {},
                                     {.seed = 91},
                                     stream);
    require(expected_count > 0 && written[0] == expected_count && !status[0] &&
                std::equal(first.data, first.data + first.size, second.data),
            "functional and prepared cascades agree");
  }

  void replay_chain(cudaStream_t stream) {
    constexpr Index n = 6;
    const CfarStencil spec{CURF_CFAR_CA, 1, CURF_CFAR_CLIPPED, {n, 0}, {0, 0}, {1, 0}, 0};
    const auto calibration = CfarCalibration::prepare(spec, .1, {}, stream);
    Buffer<float> power(n), threshold(n), margin(n), axis(n), looked_up(1), centers(1), values(1),
        gathered(1), selected_threshold(1), selected_noise(1);
    Buffer<Index> coordinates(1), detected(1), labels(1), representative(1), children(1), parent(1),
        slot(1), written(1);
    Buffer<std::uint32_t> detection_flag(1), lookup_flag(1), group_flag(1), expansion_flag(1),
        gathered_flag(1);
    Buffer<std::uint8_t> detector_over(1), expansion_over(1);
    children[0] = 1;
    values[0] = 42;
    for (Index i = 0; i < n; ++i) axis[i] = static_cast<float>(10 * i);
    const auto p = view(power, n);
    const auto t = view(threshold, n);
    const auto m = view(margin, n);
    const auto st = view(selected_threshold, 1);
    const auto sn = view(selected_noise, 1);
    const auto ax = view(axis, n);
    const auto c = view(coordinates, 1, 1);
    const auto index = view(coordinates, 1);
    const auto dn = view(detected);
    const auto df = view(detection_flag);
    const auto df_over = view(detector_over);
    const auto lu = view(looked_up, 1);
    const auto lu_points = view(looked_up, 1, 1);
    const auto lf = view(lookup_flag);
    const auto lab = view(labels, 1);
    const auto cn = view(centers, 1, 1);
    const auto rep = view(representative, 1);
    const auto gf = view(group_flag);
    const auto ch = view(children, 1);
    const auto pa = view(parent, 1);
    const auto sl = view(slot, 1);
    const auto wn = view(written);
    const auto eo = view(expansion_over);
    const auto ef = view(expansion_flag);
    const auto attr = view(values, 1, 1);
    const auto g = view(gathered, 1);
    const auto gflag = view(gathered_flag);

    Buffer<Index> cluster_count(1);
    Buffer<std::uint32_t> dbscan_status(1), codec_status(1);
    Buffer<std::uint8_t> code(1);
    Buffer<std::complex<float>> sample(1);
    const auto clustered = view(cluster_count);
    const auto dbflag = view(dbscan_status);
    const auto packed_status = view(codec_status);
    const auto raw = view(code, 1);
    const auto decoded = view(sample, 1);
    const curf_packed_iq_component in_phase{0,
                                            8,
                                            8,
                                            4,
                                            CURF_PACKED_LSB_FIRST,
                                            CURF_PACKED_LSB_FIRST,
                                            CURF_PACKED_LITTLE_ENDIAN,
                                            CURF_PACKED_UNSIGNED,
                                            1,
                                            0};
    curf_packed_iq_layout packed{1, 1, in_phase, in_phase};
    packed.q.start_bit = 4;

    const std::array<Index, 1> suppression{1};
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    cfar<float>(p.dl_tensor(),
                calibration,
                {.thresholds = t.dl_tensor(),
                 .margin = m.dl_tensor(),
                 .coordinates = c.dl_tensor(),
                 .written_count = dn.dl_tensor(),
                 .overflow = df_over.dl_tensor(),
                 .status = df.dl_tensor(),
                 .sparse_thresholds = st.dl_tensor(),
                 .sparse_noise = sn.dl_tensor()},
                {.peak_radii = suppression, .ordering = DetectionOrdering::power_descending},
                stream);
    lookup_detection_coordinates<float>(index.dl_tensor(),
                                        ax.dl_tensor(),
                                        lu.dl_tensor(),
                                        lf.dl_tensor(),
                                        dn.dl_tensor(),
                                        df.dl_tensor(),
                                        stream);
    const std::array radii{1.};
    dbscan<float>(lu_points.dl_tensor(),
                  radii,
                  1,
                  {.labels = lab.dl_tensor(),
                   .cluster_count = clustered.dl_tensor(),
                   .status = dbflag.dl_tensor()},
                  {.valid_rows = dn.dl_tensor(), .upstream_status = lf.dl_tensor()},
                  stream);
    curf::io::decode_packed_iq<float>(raw.dl_tensor(),
                                      packed,
                                      decoded.dl_tensor(),
                                      packed_status.dl_tensor(),
                                      {},
                                      {},
                                      stream);
    group_nearest_centroid_members<float>(
        lab.dl_tensor(),
        1,
        lu_points.dl_tensor(),
        {.status = gf.dl_tensor(), .representatives = rep.dl_tensor(), .centers = cn.dl_tensor()},
        {.valid_rows = dn.dl_tensor(), .upstream_status = lf.dl_tensor()},
        stream);
    expand_detection_results(ch.dl_tensor(),
                             1,
                             {.parent_rows = pa.dl_tensor(),
                              .child_slots = sl.dl_tensor(),
                              .written_count = wn.dl_tensor(),
                              .overflow = eo.dl_tensor(),
                              .status = ef.dl_tensor()},
                             {.valid_rows = dn.dl_tensor(),
                              .upstream_status = gf.dl_tensor(),
                              .upstream_overflow = df_over.dl_tensor()},
                             stream);
    gather_detection_results<float>(attr.dl_tensor(),
                                    pa.dl_tensor(),
                                    g.dl_tensor(),
                                    gflag.dl_tensor(),
                                    {.child_slots = sl.dl_tensor(),
                                     .valid_rows = wn.dl_tensor(),
                                     .upstream_status = ef.dl_tensor()},
                                    stream);
    cudaGraph_t graph = nullptr;
    check(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t replay = nullptr;
    check(cudaGraphInstantiate(&replay, graph, 0));
    const auto launch = [&](const std::array<float, n>& input) {
      std::copy(input.begin(), input.end(), power.data);
      code[0] = static_cast<std::uint8_t>(*std::max_element(input.begin(), input.end()));
      check(cudaGraphLaunch(replay, stream));
      check(cudaStreamSynchronize(stream));
      require(cluster_count[0] == detected[0] && dbscan_status[0] == lookup_flag[0],
              "DBSCAN replay observes changing active rows and status");
      require(codec_status[0] == 0 && sample[0] == std::complex<float>(code[0], 0),
              "packed IQ replay decodes current bytes");
    };
    launch({0, 0, 7, 0, 0, 0});
    require(detected[0] == 1 && written[0] == 1 && coordinates[0] == 2 && threshold[2] == 0 &&
                std::isinf(margin[2]) && selected_threshold[0] == threshold[2] &&
                selected_noise[0] == 0 && centers[0] == 20 && representative[0] == 0 &&
                parent[0] == 0 && slot[0] == 0 && gathered[0] == 42 && gathered_flag[0] == 0,
            "replayed detection, lookup, reduction and expansion");
    launch({0, 5, 0, 0, 9, 0});
    require(coordinates[0] == 4 && centers[0] == 40 && detector_over[0] == 1 &&
                expansion_over[0] == 1 && gathered_flag[0] == CURF_SPARSE_INCOMPLETE,
            "replay refreshes ordered values and preserves overflow");
    launch({1, 1, 1, 1, 1, 1});
    require(detected[0] == 0 && written[0] == 0 && detector_over[0] == 0 &&
                expansion_over[0] == 0 && representative[0] == -1 && std::isnan(looked_up[0]) &&
                std::isnan(gathered[0]) && std::isnan(selected_threshold[0]) &&
                std::isnan(selected_noise[0]) && gathered_flag[0] == CURF_GROUP_EMPTY,
            "replay refreshes zero detections and invalid padding");
    check(cudaGraphExecDestroy(replay));
    check(cudaGraphDestroy(graph));
  }

  void supplied_thresholds(cudaStream_t stream) {
    Buffer<float> power(6), map(7), thresholds(6), margins(6), selected(4), selected_margins(4);
    Buffer<Index> coordinates(4), count(2);
    Buffer<std::uint8_t> overflow(2);
    Buffer<std::uint32_t> cell_status(6), status(2);

    const std::array cuts{0.f, 3.f, 4.f, 2.f, 9.f, 1.f};
    std::copy(cuts.begin(), cuts.end(), power.data);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::array transposed{0.f, 4.f, 2.f, 1.f, nan, -1.f};
    std::copy(transposed.begin(), transposed.end(), map.data + 1);
    std::array<Index, 2> map_shape{3, 2}, map_strides{1, 3};
    const DLTensor map_tensor{map.data,
                              managed,
                              2,
                              {kDLFloat, 32, 1},
                              map_shape.data(),
                              map_strides.data(),
                              sizeof(float)};
    const auto input = view(power, 3, 2);
    const auto threshold_output = view(thresholds, 3, 2);
    const auto margin_output = view(margins, 3, 2);
    const auto cells = view(cell_status, 3, 2);
    const auto coords = view(coordinates, 2, 2, 1);
    const auto counts = view(count, 2);
    const auto over = view(overflow, 2);
    const auto flags = view(status, 2);
    const auto sparse_threshold = view(selected, 2, 2);
    const auto sparse_margin = view(selected_margins, 2, 2);
    const CfarOutputs dense{.thresholds = threshold_output.dl_tensor(),
                            .margin = margin_output.dl_tensor(),
                            .cell_status = cells.dl_tensor()};
    const CfarOutputs sparse{.coordinates = coords.dl_tensor(),
                             .written_count = counts.dl_tensor(),
                             .overflow = over.dl_tensor(),
                             .status = flags.dl_tensor(),
                             .sparse_thresholds = sparse_threshold.dl_tensor(),
                             .sparse_margin = sparse_margin.dl_tensor()};
    const CfarOptions options{.axis = 0, .ordering = DetectionOrdering::power_descending};

    cfar_with_threshold<float>(input.dl_tensor(), 0., 2, dense, {}, stream);
    check(cudaStreamSynchronize(stream));
    require(thresholds[0] == 0 && thresholds[5] == 0 && margins[0] == 0 && std::isinf(margins[1]) &&
                cell_status[1] == 0,
            "scalar zero threshold accepts zero and positive power with the defined margins");

    cfar_with_threshold<float>(input.dl_tensor(), map_tensor, 1, dense, options, stream);
    check(cudaStreamSynchronize(stream));
    require(thresholds[2] == 4 && margins[2] == 1 && thresholds[4] == 2 && margins[4] == 4.5f &&
                std::isnan(thresholds[3]) && std::isnan(margins[5]) &&
                cell_status[3] == CURF_CFAR_INVALID_THRESHOLD &&
                cell_status[5] == CURF_CFAR_INVALID_THRESHOLD,
            "strided supplied thresholds follow the logical nontrailing axis");

    const auto reject = [&](const DLTensor* source, double scalar, const DLTensor* output) {
      require(curf_cfar_with_threshold(&input.dl_tensor(),
                                       scalar,
                                       source,
                                       1,
                                       0,
                                       output,
                                       nullptr,
                                       nullptr,
                                       nullptr,
                                       nullptr,
                                       nullptr,
                                       nullptr,
                                       nullptr,
                                       nullptr,
                                       nullptr,
                                       CURF_DETECTION_SCAN_ORDER,
                                       CURF_REQUIRE_COMPLETE,
                                       stream,
                                       nullptr) == CURF_ERROR_INVALID_ARGUMENT,
              "bad supplied threshold rejected before launch");
    };
    reject(nullptr, -1., &threshold_output.dl_tensor());
    reject(nullptr, std::numeric_limits<double>::infinity(), &threshold_output.dl_tensor());
    reject(nullptr, std::numeric_limits<double>::max(), &threshold_output.dl_tensor());
    reject(nullptr, 1e-50, &threshold_output.dl_tensor());
    auto bad_map = map_tensor;
    bad_map.ndim = 1;
    reject(&bad_map, 0., &threshold_output.dl_tensor());
    bad_map = map_tensor;
    bad_map.dtype = {kDLFloat, 64, 1};
    reject(&bad_map, 0., &threshold_output.dl_tensor());
    reject(&map_tensor, 0., &map_tensor);
    require(thresholds[2] == 4 && thresholds[4] == 2, "rejection leaves dense output untouched");

    const auto reject_noise = [&](const CfarOutputs& outputs) {
      try {
        cfar_with_threshold<float>(input.dl_tensor(), 1., 1, outputs, options, stream);
      } catch (const curf::Error& error) {
        return error.status() == CURF_ERROR_INVALID_ARGUMENT;
      }
      return false;
    };
    auto dense_noise = dense;
    Buffer<float> noise(6), selected_noise(4);
    const auto noise_output = view(noise, 3, 2);
    dense_noise.noise = noise_output.dl_tensor();
    auto sparse_noise = sparse;
    const auto sparse_noise_output = view(selected_noise, 2, 2);
    sparse_noise.sparse_noise = sparse_noise_output.dl_tensor();
    require(reject_noise(dense_noise) && reject_noise(sparse_noise),
            "C++ supplied threshold rejects dense and sparse noise outputs");

    cudaGraph_t graph{};
    cudaGraphExec_t replay{};
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    cfar_with_threshold<float>(input.dl_tensor(), map_tensor, 1, sparse, options, stream);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&replay, graph, 0));
    check(cudaGraphLaunch(replay, stream));
    check(cudaStreamSynchronize(stream));
    require(count[0] == 1 && count[1] == 1 && coordinates[0] == 2 && coordinates[2] == 0 &&
                selected[0] == 2 && selected[2] == 1 && selected_margins[0] == 4.5f &&
                selected_margins[2] == 3 && std::isnan(selected[1]) && overflow[0] == 0 &&
                status[0] == 0 && status[1] == CURF_CFAR_INVALID_THRESHOLD,
            "sparse supplied thresholds use strict comparison and retain valid diagnostics");

    map[3] = 10;  // Row 2 in collection 0.
    map[4] = 3;   // Row 0 in collection 1.
    check(cudaGraphLaunch(replay, stream));
    check(cudaStreamSynchronize(stream));
    require(count[0] == 0 && count[1] == 0 && coordinates[0] == -1 && std::isnan(selected[0]) &&
                std::isnan(selected_margins[2]) && status[1] == CURF_CFAR_INVALID_THRESHOLD,
            "graph replay uses changed threshold map and refreshes the sparse tails");
    check(cudaGraphExecDestroy(replay));
    check(cudaGraphDestroy(graph));

    // Scan-order compaction retains row and column in the last two axes.
    std::copy(transposed.begin(), transposed.end(), map.data + 1);
    const auto coords_2d = view(coordinates, 2, 2);
    const auto count_2d = view(count);
    const auto overflow_2d = view(overflow);
    const auto status_2d = view(status);
    const auto threshold_2d = view(selected, 2);
    const auto margin_2d = view(selected_margins, 2);
    cfar_with_threshold<float>(input.dl_tensor(),
                               map_tensor,
                               2,
                               {.coordinates = coords_2d.dl_tensor(),
                                .written_count = count_2d.dl_tensor(),
                                .overflow = overflow_2d.dl_tensor(),
                                .status = status_2d.dl_tensor(),
                                .sparse_thresholds = threshold_2d.dl_tensor(),
                                .sparse_margin = margin_2d.dl_tensor()},
                               {},
                               stream);
    check(cudaStreamSynchronize(stream));
    require(count[0] == 2 && coordinates[0] == 0 && coordinates[1] == 1 && coordinates[2] == 2 &&
                coordinates[3] == 0 && selected[0] == 1 && selected[1] == 2 &&
                selected_margins[0] == 3 && selected_margins[1] == 4.5f && overflow[0] == 0 &&
                status[0] == CURF_CFAR_INVALID_THRESHOLD,
            "scan-order 2D supplied diagnostics use both selected coordinates");
  }

  void poisoned_rows(cudaStream_t stream) {
    // Use ordinary device storage for the index tail so initcheck can observe
    // reads of GPU memory that the test deliberately never initializes.
    Index* raw_indices = nullptr;
    check(cudaMalloc(reinterpret_cast<void**>(&raw_indices), 3 * sizeof(Index)));
    const Index valid_index = 1;
    check(
        cudaMemcpyAsync(raw_indices, &valid_index, sizeof(Index), cudaMemcpyHostToDevice, stream));
    std::array<Index, 1> shape{3};
    const DLTensor indices{raw_indices, {kDLCUDA, 0}, 1, {kDLInt, 64, 1}, shape.data(), nullptr, 0};
    Buffer<float> values(3), mapped(3);
    Buffer<Index> count(1);
    Buffer<std::uint32_t> status(1), prior(1);
    values[1] = 7;
    count[0] = 1;
    prior[0] = CURF_SPARSE_INCOMPLETE;
    const auto v = view(values, 3);
    const auto o = view(mapped, 3);
    const auto n = view(count);
    const auto f = view(status);
    const auto p = view(prior);
    const auto run = [&] {
      lookup_detection_coordinates<float>(indices,
                                          v.dl_tensor(),
                                          o.dl_tensor(),
                                          f.dl_tensor(),
                                          n.dl_tensor(),
                                          p.dl_tensor(),
                                          stream);
      check(cudaStreamSynchronize(stream));
    };
    run();
    require(mapped[0] == 7 && std::isnan(mapped[1]) && std::isnan(mapped[2]) &&
                status[0] == CURF_SPARSE_INCOMPLETE,
            "lookup guards inactive tail before reading indices");
    count[0] = 4;
    run();
    require(
        std::isnan(mapped[0]) && status[0] == (CURF_SPARSE_INCOMPLETE | CURF_SPARSE_INVALID_COUNT),
        "invalid device count guards the whole collection");
    check(cudaFree(raw_indices));
  }

  template <typename T>
  class UninitializedDevice {
   public:
    explicit UninitializedDevice(std::size_t size) {
      check(cudaMalloc(reinterpret_cast<void**>(&data), size * sizeof(T)));
    }
    UninitializedDevice(const UninitializedDevice&) = delete;
    UninitializedDevice& operator=(const UninitializedDevice&) = delete;
    ~UninitializedDevice() { static_cast<void>(cudaFree(data)); }
    void copy(std::span<const T> values, std::size_t offset, cudaStream_t stream) {
      check(cudaMemcpyAsync(data + offset,
                            values.data(),
                            values.size_bytes(),
                            cudaMemcpyHostToDevice,
                            stream));
    }
    T* data = nullptr;
  };

  void poisoned_expansion(cudaStream_t stream) {
    UninitializedDevice<Index> children(4), gathered_parents(4), gathered_slots(4);
    const std::array<Index, 3> counts{1, 0, 2};
    children.copy(counts, 0, stream);
    std::array<Index, 1> four{4};
    DLTensor input{children.data, {kDLCUDA, 0}, 1, {kDLInt, 64, 1}, four.data(), nullptr, 0};
    Buffer<Index> valid(1), parents(4), slots(4), written(1);
    Buffer<std::uint32_t> flags(1), gathered_flags(1);
    Buffer<std::uint8_t> overflow(1);
    valid[0] = 3;
    const auto n = view(valid);
    const auto parent = view(parents, 4);
    const auto slot = view(slots, 4);
    const auto w = view(written);
    const auto flag = view(flags);
    const auto over = view(overflow);
    const auto expand = [&](Index extent, PartialResults policy) {
      expand_detection_results(input,
                               extent,
                               {.parent_rows = parent.dl_tensor(),
                                .child_slots = slot.dl_tensor(),
                                .written_count = w.dl_tensor(),
                                .overflow = over.dl_tensor(),
                                .status = flag.dl_tensor()},
                               {.valid_rows = n.dl_tensor(), .partial = policy},
                               stream);
      check(cudaStreamSynchronize(stream));
    };
    expand(2, PartialResults::require_complete);
    require(written[0] == 3 && parents[0] == 0 && parents[1] == 2 && slots[1] == 0 &&
                slots[2] == 1 && parents[3] == -1 && flags[0] == 0,
            "guarded multi-child expansion");

    const std::array<Index, 3> pfx_parents{0, 2, 2}, pfx_slots{0, 0, 1};
    gathered_parents.copy(pfx_parents, 0, stream);
    gathered_slots.copy(pfx_slots, 0, stream);
    DLTensor parent_input = input, slot_input = input;
    parent_input.data = gathered_parents.data;
    slot_input.data = gathered_slots.data;
    UninitializedDevice<std::int32_t> attributes(16);
    const std::array<std::int32_t, 2> first{-2, 3};
    const std::array<std::int32_t, 4> later{41, -43, 44, 45};
    attributes.copy(first, 0, stream);
    attributes.copy(later, 8, stream);
    const auto source = curf::make_tensor_descriptor(attributes.data,
                                                     std::array<Index, 3>{4, 2, 2},
                                                     DLDevice{kDLCUDA, 0});
    const auto needed =
        gather_detection_requirements<std::int32_t>(source.dl_tensor(), parent_input);
    require(needed.output.shape == std::vector<Index>{4, 2} &&
                needed.output.storage_bytes == 8 * sizeof(std::int32_t) &&
                needed.validation_status && needed.validation_status->shape.empty(),
            "gather query appends trailing attributes and reports scalar status");
    Buffer<std::int32_t> result(8);
    const auto output = view(result, 4, 2);
    const auto out_flags = view(gathered_flags);
    const auto gather = [&] {
      gather_detection_results<std::int32_t>(source.dl_tensor(),
                                             parent_input,
                                             output.dl_tensor(),
                                             out_flags.dl_tensor(),
                                             {.child_slots = slot_input,
                                              .valid_rows = w.dl_tensor(),
                                              .upstream_status = flag.dl_tensor()},
                                             stream);
      check(cudaStreamSynchronize(stream));
    };
    gather();
    require(std::equal(result.data,
                       result.data + 8,
                       std::array<std::int32_t, 8>{-2, 3, 41, -43, 44, 45, 0, 0}.begin()),
            "gather preserves full signed attribute rows without reading poisoned fields");
    const std::array<Index, 1> bad_slot{9};
    gathered_slots.copy(bad_slot, 2, stream);
    gather();
    require(gathered_flags[0] == CURF_SPARSE_INVALID_INDEX && result[4] == 0,
            "invalid active gather slot flagged before payload access");

    const auto row_source = curf::make_tensor_descriptor(attributes.data,
                                                         std::array<Index, 2>{7, 2},
                                                         DLDevice{kDLCUDA, 0});
    const std::array<Index, 3> parent_only{0, 4, 7};
    gathered_parents.copy(parent_only, 0, stream);
    const auto parent_needed =
        gather_detection_requirements<std::int32_t>(row_source.dl_tensor(), parent_input, false);
    require(parent_needed.output.shape == std::vector<Index>{4, 2},
            "parent-only query retains the full attribute row");
    gather_detection_results<std::int32_t>(
        row_source.dl_tensor(),
        parent_input,
        output.dl_tensor(),
        out_flags.dl_tensor(),
        {.valid_rows = w.dl_tensor(), .upstream_status = flag.dl_tensor()},
        stream);
    check(cudaStreamSynchronize(stream));
    require(gathered_flags[0] == CURF_SPARSE_INVALID_INDEX && result[0] == -2 && result[1] == 3 &&
                result[2] == 41 && result[3] == -43 && result[4] == 0 && result[5] == 0 &&
                result[6] == 0 && result[7] == 0,
            "parent-only gather guards active indices and preserves integer attributes");

    expand(1, PartialResults::require_complete);
    require(written[0] == 0 && flags[0] == CURF_SPARSE_INVALID_COUNT,
            "invalid child counts empty the collection");
    const std::array<Index, 3> overflowing{INT64_MAX, 1, 0};
    children.copy(overflowing, 0, stream);
    expand(INT64_MAX, PartialResults::allow_partial);
    require(written[0] == 0 && flags[0] == CURF_SPARSE_INVALID_COUNT, "child sum saturates");
    const std::array<Index, 3> excess{3, 0, 3};
    children.copy(excess, 0, stream);
    expand(3, PartialResults::allow_partial);
    require(overflow[0] && written[0] == 4 && parents[3] == 2 && slots[3] == 0 && flags[0] == 0,
            "bounded partial expansion retains parent-slot order");
  }

  void excluded_groups(cudaStream_t stream) {
    UninitializedDevice<float> points(8);
    const std::array<float, 3> first{0, std::numeric_limits<float>::quiet_NaN(), .25f};
    const std::array<float, 2> second{5, 9};
    points.copy(first, 0, stream);
    points.copy(second, 4, stream);
    const auto p = curf::make_tensor_descriptor(points.data,
                                                std::array<Index, 3>{2, 4, 1},
                                                DLDevice{kDLCUDA, 0});
    Buffer<Index> active(2), labels(8), clusters(2), selected(6);
    Buffer<std::uint32_t> flags(2), aggregate(2), per_group(6);
    active[0] = 3;
    active[1] = 2;
    const auto n = view(active, 2);
    const auto l = view(labels, 2, 4);
    const auto cl = view(clusters, 2);
    const auto f = view(flags, 2);
    const auto r = view(selected, 2, 3);
    const auto stat = view(aggregate, 2);
    const auto detail = view(per_group, 2, 3);
    dbscan<float>(
        p.dl_tensor(),
        1.,
        1,
        {.labels = l.dl_tensor(), .cluster_count = cl.dl_tensor(), .status = f.dl_tensor()},
        {.valid_rows = n.dl_tensor()},
        stream);
    group_first(l.dl_tensor(),
                cl.dl_tensor(),
                {.status = stat.dl_tensor(),
                 .representatives = r.dl_tensor(),
                 .group_status = detail.dl_tensor()},
                {.valid_rows = n.dl_tensor(), .upstream_status = f.dl_tensor()},
                stream);
    check(cudaStreamSynchronize(stream));
    require(labels[1] == CURF_DBSCAN_INACTIVE && labels[3] == CURF_DBSCAN_INACTIVE &&
                selected[0] == 0 && selected[3] == 0 && selected[4] == 1 &&
                aggregate[0] == CURF_SPARSE_INVALID_VALUE && aggregate[1] == 0,
            "DBSCAN excluded active row chains directly into device-count reduction");

    UninitializedDevice<Index> labels_with_tail(8);
    const std::array<Index, 3> first_labels{0, -2, 9};
    const std::array<Index, 2> second_labels{0, 1};
    labels_with_tail.copy(first_labels, 0, stream);
    labels_with_tail.copy(second_labels, 4, stream);
    auto label_descriptor = l.dl_tensor();
    label_descriptor.data = labels_with_tail.data;
    label_descriptor.device = {kDLCUDA, 0};
    Buffer<float> centers(6);
    const auto center = view(centers, 2, 3, 1);
    group_centroids<float>(label_descriptor,
                           Index{3},
                           p.dl_tensor(),
                           {.status = stat.dl_tensor(),
                            .centers = center.dl_tensor(),
                            .group_status = detail.dl_tensor()},
                           {.valid_rows = n.dl_tensor()},
                           stream);
    check(cudaStreamSynchronize(stream));
    require(aggregate[0] == (CURF_GROUP_INVALID_LABEL | CURF_GROUP_EMPTY) &&
                per_group[1] == CURF_GROUP_EMPTY && centers[0] == 0 && centers[3] == 5 &&
                centers[4] == 9,
            "guarded reduction reports empty and invalid groups");
  }

  void calibration_lifetime_and_axis(cudaStream_t stream) {
    CfarCalibration calibration;
    require(!calibration, "default calibration is empty");
    const auto stencil = make_cfar_stencil_1d(CfarMethod::ca, BoundaryMode::clipped, 3, 0, 1);
    calibration = CfarCalibration::prepare(stencil, .1, {.seed = 0}, stream);
    union CalibrationQueryOutputs {
      curf_cfar_calibration_info info;
      const double* coefficients;
    };
    CalibrationQueryOutputs overlapping{};
    overlapping.info.independent_looks = 94;
    curf_error query_error = CURF_ERROR_INIT;
    require(curf_cfar_get(calibration.get(),
                          &overlapping.info,
                          &overlapping.coefficients,
                          &query_error) == CURF_ERROR_INVALID_ARGUMENT &&
                overlapping.info.independent_looks == 94,
            "overlapping calibration query outputs are rejected before writing");
    const double* coefficients = nullptr;
    require(curf_cfar_get(calibration.get(), &overlapping.info, &coefficients, &query_error) ==
                    CURF_SUCCESS &&
                overlapping.info.independent_looks == 1 && coefficients,
            "calibration query accepts distinct outputs");
    bool context_rejected = false;
    std::thread outside_context([&] {
      try {
        calibration.close();
      } catch (const curf::Error& error) {
        context_rejected = error.status() == CURF_ERROR_INVALID_ARGUMENT;
      }
    });
    outside_context.join();
    require(context_rejected && calibration, "wrong-context close keeps a live calibration");

    Buffer<float> power(6), positive(6), negative(6);
    for (Index i = 0; i < 6; ++i) power[i] = static_cast<float>(i + 1);
    const auto p = view(power, 3, 2);
    const auto first = view(positive, 3, 2);
    const auto second = view(negative, 3, 2);
    cfar_thresholds<float>(p.dl_tensor(), calibration, first.dl_tensor(), 0, stream);
    cfar_thresholds<float>(p.dl_tensor(), calibration, second.dl_tensor(), -2, stream);
    check(cudaStreamSynchronize(stream));
    require(std::equal(positive.data, positive.data + 6, negative.data),
            "negative non-trailing axis agrees with its positive spelling");
    require(cfar_requirements<float>(p.dl_tensor(), 1, -2, 1).coordinates.shape ==
                std::vector<Index>{2, 1, 1},
            "negative-axis sizing agrees with execution");
    calibration.close();
    require(!calibration, "successful close empties calibration");
    calibration.close();
  }

  void cfar_outcomes(cudaStream_t stream) {
    const auto stencil = make_cfar_stencil_1d(CfarMethod::ca, BoundaryMode::clipped, 3, 0, 1);
    const auto calibration = CfarCalibration::import(stencil,
                                                     std::array{0., 2., 2.},
                                                     1,
                                                     CfarTableFormat::native,
                                                     stream);
    Buffer<float> power(3), thresholds(3), margin(3);
    Buffer<std::uint32_t> status(3);
    const auto p = view(power, 3);
    const auto t = view(thresholds, 3);
    const auto m = view(margin, 3);
    const auto f = view(status, 3);
    const auto evaluate = [&] {
      cfar_thresholds<float>(p.dl_tensor(),
                             calibration,
                             t.dl_tensor(),
                             {},
                             m.dl_tensor(),
                             f.dl_tensor(),
                             {},
                             -1,
                             stream);
      check(cudaStreamSynchronize(stream));
    };
    std::fill_n(power.data, power.size, 0.f);
    evaluate();
    require(thresholds[1] == 0 && margin[1] == 0 && status[1] == 0, "zero CUT at zero threshold");
    power[0] = std::numeric_limits<float>::max();
    evaluate();
    require(status[1] == 0, "representable large threshold");
    power[2] = power[0];
    evaluate();
    require(status[1] == CURF_CFAR_UNREPRESENTABLE && std::isnan(thresholds[1]),
            "overflowed threshold has explicit status");
    power[0] = -1;
    evaluate();
    require(status[1] == CURF_CFAR_INVALID_POWER, "invalid reference is reported");
    try {
      cfar_thresholds<float>(p.dl_tensor(), calibration, p.dl_tensor(), -1, stream);
      throw std::runtime_error("aliased CFAR output was accepted");
    } catch (const curf::Error& error) {
      require(error.status() == CURF_ERROR_INVALID_ARGUMENT, "CFAR alias error");
    }
  }

  void detection_workspace(cudaStream_t stream) {
    std::uint64_t scan_bytes = 0, cluster_bytes = 0;
    curf_error error = CURF_ERROR_INIT;
    curf::detail::checked(
        curf_compact_detections_scan_workspace_size(4, &scan_bytes, stream, &error),
        error);
    curf::detail::checked(curf_dbscan_workspace_size(1, 3, 1, &cluster_bytes, stream, &error),
                          error);
    require(scan_bytes > 1 && cluster_bytes > 1, "nonempty detection workspace requirements");
    Buffer<std::uint8_t> workspace(std::max(scan_bytes, cluster_bytes) + 1), mask(4), overflow(1),
        core(3), sizes_overflow(1);
    Buffer<Index> coordinates(3), written(1),
        labels((cluster_bytes + sizeof(Index) - 1) / sizeof(Index)), clusters(1), sizes(3);
    Buffer<std::uint32_t> scan_status(1), cluster_status(1);
    Buffer<double> points(3);
    const std::array<std::uint8_t, 4> hits{1, 1, 0, 1};
    std::copy(hits.begin(), hits.end(), mask.data);
    points[0] = 0.;
    points[1] = .25;
    points[2] = 4.;
    written[0] = clusters[0] = -1;
    const auto undersized = view(workspace, 1);
    const auto m = view(mask, 4), co = view(core, 3);
    const auto o = view(overflow), so = view(sizes_overflow);
    const auto xy = view(coordinates, 3, 1);
    const auto n = view(written), c = view(clusters);
    const auto l = view(labels, 3), z = view(sizes, 3);
    const auto ss = view(scan_status), cs = view(cluster_status);
    const auto p = view(points, 3, 1);
    const double radius = 1.;
    const auto scan = [&](const DLTensor& scratch) {
      return curf_compact_detections_scan_with_workspace(&m.dl_tensor(),
                                                         1,
                                                         &xy.dl_tensor(),
                                                         &n.dl_tensor(),
                                                         &o.dl_tensor(),
                                                         &ss.dl_tensor(),
                                                         CURF_ALLOW_PARTIAL,
                                                         &scratch,
                                                         stream,
                                                         &error);
    };
    const auto cluster = [&](const DLTensor* scratch,
                             std::uint32_t metric = CURF_DBSCAN_EUCLIDEAN) {
      return curf_dbscan_with_workspace(&p.dl_tensor(),
                                        &n.dl_tensor(),
                                        &ss.dl_tensor(),
                                        &radius,
                                        1,
                                        2,
                                        CURF_DBSCAN_SIZE_DESCENDING,
                                        &l.dl_tensor(),
                                        &c.dl_tensor(),
                                        &cs.dl_tensor(),
                                        &z.dl_tensor(),
                                        &so.dl_tensor(),
                                        metric,
                                        &co.dl_tensor(),
                                        scratch,
                                        stream,
                                        &error);
    };
    require(cluster(&undersized.dl_tensor(), 0) == CURF_ERROR_INVALID_ARGUMENT &&
                std::string_view(error.operation) == "curf_dbscan_with_workspace",
            "Explicit-workspace DBSCAN rejects the internal metric sentinel under its own name");
    require(curf_dbscan_ex(&p.dl_tensor(),
                           &n.dl_tensor(),
                           nullptr,
                           &radius,
                           1,
                           2,
                           CURF_DBSCAN_COMPONENT_ORDER,
                           &l.dl_tensor(),
                           &c.dl_tensor(),
                           &cs.dl_tensor(),
                           nullptr,
                           nullptr,
                           0,
                           &co.dl_tensor(),
                           stream,
                           &error) == CURF_ERROR_INVALID_ARGUMENT &&
                std::string_view(error.operation) == "curf_dbscan_ex",
            "Extended DBSCAN rejects the internal metric sentinel under its own name");
    require(scan(undersized.dl_tensor()) == CURF_ERROR_INVALID_ARGUMENT &&
                cluster(&undersized.dl_tensor()) == CURF_ERROR_INVALID_ARGUMENT,
            "undersized detection workspace rejected");
    check(cudaStreamSynchronize(stream));
    require(written[0] == -1 && clusters[0] == -1, "workspace rejection leaves output untouched");
    auto scan_work = view(workspace, scan_bytes);
    auto cluster_work = view(workspace, cluster_bytes);
    DLTensor misaligned = cluster_work.dl_tensor();
    misaligned.byte_offset = 1;
    DLTensor aliased = cluster_work.dl_tensor();
    aliased.data = labels.data;
    require(cluster(nullptr) == CURF_ERROR_INVALID_ARGUMENT &&
                cluster(&misaligned) == CURF_ERROR_INVALID_ARGUMENT &&
                cluster(&aliased) == CURF_ERROR_INVALID_ARGUMENT &&
                curf_dbscan_workspace_size(1,
                                           CURF_DBSCAN_MAX_ROWS + 1,
                                           0,
                                           &cluster_bytes,
                                           stream,
                                           &error) == CURF_ERROR_NOT_SUPPORTED,
            "DBSCAN rejects invalid workspace descriptors and over-limit capacity");
    cudaGraph_t graph{};
    cudaGraphExec_t replay{};
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    curf::detail::checked(scan(scan_work.dl_tensor()), error);
    curf::detail::checked(cluster(&cluster_work.dl_tensor()), error);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&replay, graph, 0));
    check(cudaGraphLaunch(replay, stream));
    check(cudaStreamSynchronize(stream));
    check(cudaGraphExecDestroy(replay));
    check(cudaGraphDestroy(graph));
    require(written[0] == 3 && coordinates[0] == 0 && coordinates[1] == 1 && coordinates[2] == 3 &&
                scan_status[0] == 0 && !overflow[0],
            "scan uses its queried workspace size");
    require(clusters[0] == 1 && cluster_status[0] == 0 && labels[0] == 0 && labels[1] == 0 &&
                labels[2] == CURF_DBSCAN_NOISE && core[0] && core[1] && !core[2] && sizes[0] == 2 &&
                !sizes_overflow[0],
            "DBSCAN reuses the same workspace at its queried size");
  }

  template <typename T>
  void grouping_metrics(cudaStream_t stream) {
    Buffer<T> points(8);
    Buffer<Index> labels(4), active(1), count(1);
    Buffer<std::uint32_t> flags(1);
    Buffer<std::uint8_t> core(4);
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const std::array<T, 8> samples{0, 0, static_cast<T>(.6), static_cast<T>(.6), 2, 0, nan, nan};
    std::copy(samples.begin(), samples.end(), points.data);
    active[0] = 3;
    const auto p = view(points, 4, 2);
    const auto l = view(labels, 4);
    const auto a = view(active);
    const auto c = view(count);
    const auto f = view(flags);
    const auto m = view(core, 4);
    const auto run = [&](DbscanMetric metric, std::array<double, 2> radii) {
      dbscan<T>(p.dl_tensor(),
                radii,
                2,
                {.labels = l.dl_tensor(),
                 .cluster_count = c.dl_tensor(),
                 .status = f.dl_tensor(),
                 .core_mask = m.dl_tensor()},
                {.valid_rows = a.dl_tensor(), .metric = metric},
                stream);
      check(cudaStreamSynchronize(stream));
      require(flags[0] == 0 && !core[3] && labels[3] == CURF_DBSCAN_INACTIVE,
              "DBSCAN core flags never include the inactive tail");
    };
    run(DbscanMetric::euclidean, {1, 1});
    require(count[0] == 1 && core[0] && core[1] && !core[2],
            "Euclidean metric makes the two diagonal neighbors core");
    run(DbscanMetric::manhattan, {1, 1});
    require(count[0] == 0 && !core[0] && !core[1] && !core[2],
            "Manhattan distance rejects the diagonal neighbors");
    run(DbscanMetric::manhattan, {0, 0});
    require(count[0] == 1 && core[0] && core[1] && core[2],
            "All ignored features make every active row a neighbor");
  }

  void grouping(cudaStream_t stream) {
    Buffer<double> points(22), centers(2), scores(11);
    Buffer<Index> labels(11), active(1), clusters(1), sizes(1), representatives(2);
    Buffer<std::uint32_t> flags(1), group_flags(1);
    Buffer<std::uint8_t> overflow(1);
    const std::array x{-.9, -1.7, -1.75, -1.8, .9, 1.7, 1.75, 1.8, 0., 10.};
    for (std::size_t i = 0; i < x.size(); ++i) {
      points[2 * i] = x[i];
      points[2 * i + 1] = std::numeric_limits<double>::quiet_NaN();
      scores[i] = x[i];
    }
    points[20] = 0;
    active[0] = 10;
    const auto p = view(points, 11, 2);
    const auto l = view(labels, 11);
    const auto a = view(active);
    const auto c = view(clusters);
    const auto s = view(sizes, 1);
    const auto f = view(flags);
    const auto of = view(overflow);
    const std::array radii{1., 0.};
    dbscan<double>(p.dl_tensor(),
                   radii,
                   4,
                   {.labels = l.dl_tensor(),
                    .cluster_count = c.dl_tensor(),
                    .status = f.dl_tensor(),
                    .sizes = s.dl_tensor(),
                    .sizes_overflow = of.dl_tensor()},
                   {.valid_rows = a.dl_tensor(), .ordering = ClusterOrdering::size_descending},
                   stream);
    check(cudaStreamSynchronize(stream));
    const std::array<Index, 11> expected{0, 0, 0, 0, 1, 1, 1, 1, 0, -1, -2};
    require(std::equal(expected.begin(), expected.end(), labels.data) && clusters[0] == 2 &&
                sizes[0] == 5 && overflow[0] == 1 && flags[0] == 0,
            "deterministic DBSCAN core, ambiguous border, noise and bounded sizes");

    const auto real_points = matrix(points, 11, 1, 2, 1);
    const auto center = view(centers, 2, 1);
    const auto selected = view(representatives, 2);
    const auto status = view(group_flags);
    const auto score = view(scores, 11);
    group_nearest_centroid_members<double>(
        l.dl_tensor(),
        c.dl_tensor(),
        real_points.dl_tensor(),
        {.status = status.dl_tensor(),
         .representatives = selected.dl_tensor(),
         .centers = center.dl_tensor()},
        {.valid_rows = a.dl_tensor(), .upstream_status = f.dl_tensor()},
        stream);
    check(cudaStreamSynchronize(stream));
    near(centers[0], -1.23, "centroid of actual cluster members");
    near(centers[1], 1.5375, "second cluster centroid");
    require(representatives[0] == 0 && representatives[1] == 5 && group_flags[0] == 0,
            "nearest centroid is an actual source row");
    group_nearest_members<double>(
        l.dl_tensor(),
        2,
        real_points.dl_tensor(),
        center.dl_tensor(),
        {.status = status.dl_tensor(), .representatives = selected.dl_tensor()},
        {.valid_rows = a.dl_tensor()},
        stream);
    check(cudaStreamSynchronize(stream));
    require(representatives[0] == 0 && representatives[1] == 5, "supplied center equivalence");
    group_argmax<double>(l.dl_tensor(),
                         c.dl_tensor(),
                         score.dl_tensor(),
                         {.status = status.dl_tensor(), .representatives = selected.dl_tensor()},
                         {.valid_rows = a.dl_tensor()},
                         stream);
    check(cudaStreamSynchronize(stream));
    require(representatives[0] == 8 && representatives[1] == 7, "caller score argmax");
    std::fill_n(scores.data, scores.size, 0.);
    group_centroids<double>(l.dl_tensor(),
                            2,
                            real_points.dl_tensor(),
                            {.status = status.dl_tensor(), .centers = center.dl_tensor()},
                            {.weights = score.dl_tensor(), .valid_rows = a.dl_tensor()},
                            stream);
    check(cudaStreamSynchronize(stream));
    require(group_flags[0] == CURF_GROUP_INVALID_WEIGHT && std::isnan(centers[0]) &&
                std::isnan(centers[1]),
            "zero weighted totals are unusable");
    group_first(l.dl_tensor(),
                3,
                {.status = status.dl_tensor(), .representatives = selected.dl_tensor()},
                {.valid_rows = a.dl_tensor()},
                stream);
    check(cudaStreamSynchronize(stream));
    require(group_flags[0] == CURF_GROUP_INVALID_COUNT && representatives[0] == -1,
            "group capacity failure prevents unsafe reads");
  }

  void ranked_size_limit(cudaStream_t stream) {
    // These descriptors test pre-launch size validation without allocating their nominal spans.
    Buffer<Index> storage(1);
    for (auto shape : {std::array<Index, 2>{2, INT32_MAX / 2 + 1},
                       std::array<Index, 2>{Index{INT32_MAX} + 1, 1}}) {
      std::array<Index, 3> coordinates_shape{shape[0], 1, 1};
      const DLTensor mask{storage.data, managed, 2, {kDLUInt, 8, 1}, shape.data(), nullptr, 0};
      const DLTensor power{storage.data, managed, 2, {kDLFloat, 32, 1}, shape.data(), nullptr, 0};
      const DLTensor coordinates{storage.data,
                                 managed,
                                 3,
                                 {kDLInt, 64, 1},
                                 coordinates_shape.data(),
                                 nullptr,
                                 0};
      const DLTensor count{storage.data, managed, 1, {kDLInt, 64, 1}, shape.data(), nullptr, 0};
      const DLTensor overflow{storage.data, managed, 1, {kDLUInt, 8, 1}, shape.data(), nullptr, 0};
      const DLTensor status{storage.data, managed, 1, {kDLUInt, 32, 1}, shape.data(), nullptr, 0};
      require(curf_compact_detections(&mask,
                                      &power,
                                      1,
                                      &coordinates,
                                      &count,
                                      &overflow,
                                      &status,
                                      CURF_DETECTION_POWER_DESCENDING,
                                      CURF_REQUIRE_COMPLETE,
                                      stream,
                                      nullptr) == CURF_ERROR_NOT_SUPPORTED,
              "ranked selection rejects oversized total or segment count before launch");
    }
  }

  void cluster_ordering(cudaStream_t stream) {
    Buffer<float> points(32);
    Buffer<Index> labels(16), count(2), sizes(6);
    Buffer<std::uint32_t> status(2);
    Buffer<std::uint8_t> overflow(2);
    const std::array values{0.f, .25f, 10.f, 10.25f, 10.5f, 20.f, 20.25f, 20.5f};
    for (Index i = 0; i < 8; ++i) {
      points[2 * i] = values[i];
      points[2 * i + 1] = 0;
      points[16 + 2 * i] = 0;
      points[16 + 2 * i + 1] = values[i];
    }
    const auto p = view(points, 2, 8, 2);
    const auto l = view(labels, 2, 8);
    const auto c = view(count, 2);
    const auto s = view(sizes, 2, 3);
    const auto f = view(status, 2);
    const auto o = view(overflow, 2);
    const std::array radii{1., 1.};
    const auto evaluate = [&](ClusterOrdering ordering,
                              const std::array<Index, 8>& expected,
                              const std::array<Index, 3>& expected_sizes) {
      dbscan<float>(p.dl_tensor(),
                    radii,
                    2,
                    {.labels = l.dl_tensor(),
                     .cluster_count = c.dl_tensor(),
                     .status = f.dl_tensor(),
                     .sizes = s.dl_tensor(),
                     .sizes_overflow = o.dl_tensor()},
                    {.ordering = ordering},
                    stream);
      check(cudaStreamSynchronize(stream));
      for (Index item = 0; item < 2; ++item)
        require(
            std::equal(expected.begin(), expected.end(), labels.data + 8 * item) &&
                std::equal(expected_sizes.begin(), expected_sizes.end(), sizes.data + 3 * item) &&
                count[item] == 3 && !status[item] && !overflow[item],
            "DBSCAN ordering and size ties across transposed batches");
    };
    evaluate(ClusterOrdering::component_order, {0, 0, 1, 1, 1, 2, 2, 2}, {2, 3, 3});
    evaluate(ClusterOrdering::size_descending, {2, 2, 0, 0, 0, 1, 1, 1}, {3, 3, 2});
  }

  void packed_edges(cudaStream_t stream) {
    using namespace curf::io;
    Buffer<std::uint8_t> storage(48);
    Buffer<std::complex<double>> samples(6);
    Buffer<std::complex<float>> floats(3);
    Buffer<std::uint32_t> flags(1);
    const auto status = view(flags);
    const auto raw = curf::make_tensor_descriptor(storage.data,
                                                  std::array<Index, 1>{24},
                                                  std::array<Index, 1>{2},
                                                  managed);
    const auto output = curf::make_tensor_descriptor(samples.data,
                                                     std::array<Index, 1>{3},
                                                     std::array<Index, 1>{2},
                                                     managed);
    const auto low = BitOrder::lsb_first;
    const auto little = ByteOrder::little;
    const PackedIqLayout integer{
        3,
        2,
        make_packed_iq_component({.start_bit = 0,
                                  .sample_stride_bits = 32,
                                  .row_stride_bits = 96,
                                  .width_bits = 32,
                                  .stream_bit_order = low,
                                  .code_bit_order = low,
                                  .byte_order = little,
                                  .mapping = PackedMapping::twos_complement}),
        make_packed_iq_component({.start_bit = 128,
                                  .sample_stride_bits = 1,
                                  .row_stride_bits = 24,
                                  .width_bits = 1,
                                  .stream_bit_order = low,
                                  .code_bit_order = low,
                                  .byte_order = little,
                                  .mapping = PackedMapping::twos_complement})};
    const auto write_word = [&](int logical_offset, std::uint32_t word) {
      for (unsigned byte = 0; byte < 4; ++byte)
        storage[2 * (logical_offset + byte)] = static_cast<std::uint8_t>(word >> (8 * byte));
    };
    write_word(0, UINT32_C(0x80000000));
    write_word(4, UINT32_C(0x7fffffff));
    write_word(12, UINT32_MAX);
    storage[32] = 0b01;
    storage[38] = 0b01;
    decode_packed_iq<double>(raw.dl_tensor(),
                             integer,
                             output.dl_tensor(),
                             status.dl_tensor(),
                             {},
                             {},
                             stream);
    check(cudaStreamSynchronize(stream));
    require(!flags[0] && samples[0] == std::complex<double>(INT32_MIN, -1) &&
                samples[2] == std::complex<double>(INT32_MAX, 0) &&
                samples[4] == std::complex<double>(-1, -1),
            "strided multi-row planar packed decoding with a short final row");
    auto unsigned_layout = integer;
    unsigned_layout.i.mapping = CURF_PACKED_UNSIGNED;
    const auto float_out = view(floats, 3);
    decode_packed_iq<float>(raw.dl_tensor(),
                            unsigned_layout,
                            float_out.dl_tensor(),
                            status.dl_tensor(),
                            {},
                            {},
                            stream);
    check(cudaStreamSynchronize(stream));
    require(
        !flags[0] && floats[2].real() == static_cast<float>(UINT32_MAX) && floats[2].imag() == -1,
        "float storage of unsigned 32-bit maximum");
    unsigned_layout.sample_count = 0;
    const auto empty = view(floats, 0);
    flags[0] = 123;
    decode_packed_iq<float>(raw.dl_tensor(),
                            unsigned_layout,
                            empty.dl_tensor(),
                            status.dl_tensor(),
                            {},
                            {},
                            stream);
    check(cudaStreamSynchronize(stream));
    require(!flags[0], "empty packed decode initializes status");
  }

  void packed(cudaStream_t stream) {
    using namespace curf::io;
    Buffer<std::uint8_t> bytes(4);
    Buffer<std::complex<double>> output(4);
    Buffer<std::uint32_t> status(1);
    const auto raw = view(bytes, 4);
    const auto flags = view(status);
    auto component = [](std::uint64_t start, std::uint32_t mapping) {
      return PackedIqComponent{start,
                               4,
                               8,
                               2,
                               CURF_PACKED_LSB_FIRST,
                               CURF_PACKED_LSB_FIRST,
                               CURF_PACKED_LITTLE_ENDIAN,
                               mapping,
                               1.,
                               0.};
    };
    const PackedIqLayout interleaved{4,
                                     2,
                                     component(0, CURF_PACKED_UNSIGNED),
                                     component(2, CURF_PACKED_TWOS_COMPLEMENT)};
    const auto requirements = decode_packed_iq_requirements<double>(interleaved);
    require(requirements.minimum_input_bytes == 2 && requirements.samples.storage_bytes == 64,
            "packed sizing");
    bytes[0] = 0xe4;
    bytes[1] = 0x1b;
    const auto samples = view(output, 4);
    decode_packed_iq<double>(raw.dl_tensor(),
                             interleaved,
                             samples.dl_tensor(),
                             flags.dl_tensor(),
                             {},
                             {},
                             stream);
    check(cudaStreamSynchronize(stream));
    const std::array<std::complex<double>, 4> expected{{{0, 1}, {2, -1}, {3, -2}, {1, 0}}};
    require(status[0] == 0 && std::equal(expected.begin(), expected.end(), output.data),
            "interleaved 2-bit fixtures");

    auto with_levels = interleaved;
    with_levels.i.mapping = CURF_PACKED_CODE_LEVELS;
    Buffer<double> levels(4);
    levels[0] = -3;
    levels[1] = 1.5;
    levels[2] = std::numeric_limits<double>::quiet_NaN();
    levels[3] = 15;
    const auto mapping = view(levels, 4);
    decode_packed_iq<double>(raw.dl_tensor(),
                             with_levels,
                             samples.dl_tensor(),
                             flags.dl_tensor(),
                             mapping.dl_tensor(),
                             {},
                             stream);
    check(cudaStreamSynchronize(stream));
    require(status[0] == CURF_PACKED_INVALID_VALUE && output[0].real() == -3 &&
                std::isnan(output[1].real()) && std::isnan(output[1].imag()) &&
                output[2].real() == 15 && output[3].real() == 1.5,
            "explicit packed code levels and nonfinite mapped-value status");

    bytes[0] = 0xd8;
    bytes[1] = 0x55;
    bytes[2] = 0x6c;
    bytes[3] = 0xa0;
    const PackedIqLayout crossing{1,
                                  1,
                                  {3,
                                   0,
                                   0,
                                   12,
                                   CURF_PACKED_LSB_FIRST,
                                   CURF_PACKED_LSB_FIRST,
                                   CURF_PACKED_LITTLE_ENDIAN,
                                   CURF_PACKED_TWOS_COMPLEMENT,
                                   .5,
                                   2.},
                                  {16,
                                   0,
                                   0,
                                   12,
                                   CURF_PACKED_MSB_FIRST,
                                   CURF_PACKED_MSB_FIRST,
                                   CURF_PACKED_BIG_ENDIAN,
                                   CURF_PACKED_OFFSET_BINARY,
                                   2.,
                                   -5.}};
    const auto one = view(output, 1);
    decode_packed_iq<double>(raw.dl_tensor(),
                             crossing,
                             one.dl_tensor(),
                             flags.dl_tensor(),
                             {},
                             {},
                             stream);
    check(cudaStreamSynchronize(stream));
    require(output[0] == std::complex(-672.5, -625.) && status[0] == 0,
            "cross-byte planar endian and scale fixture");
    const auto truncated = view(bytes, 3);
    require(curf_decode_packed_iq(&truncated.dl_tensor(),
                                  &crossing,
                                  nullptr,
                                  nullptr,
                                  &one.dl_tensor(),
                                  &flags.dl_tensor(),
                                  stream,
                                  nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "packed input checked before launch");
  }
}  // namespace

int main(int argc, char** argv) {
  try {
    budget_and_requirements();
    mapping_requirements();
    if (argc > 1 && std::string_view(argv[1]) == "--host") return 0;
    const Stream stream;
    stencils(stream.value);
    imported_calibration(stream.value);
    compact_and_cascade(stream.value);
    multi_tile_scan(stream.value);
    multi_tile_ranking(stream.value);
    functional_calibration(stream.value);
    replay_chain(stream.value);
    supplied_thresholds(stream.value);
    poisoned_rows(stream.value);
    poisoned_expansion(stream.value);
    excluded_groups(stream.value);
    calibration_lifetime_and_axis(stream.value);
    cfar_outcomes(stream.value);
    detection_workspace(stream.value);
    grouping_metrics<float>(stream.value);
    grouping_metrics<double>(stream.value);
    grouping(stream.value);
    cluster_ordering(stream.value);
    ranked_size_limit(stream.value);
    packed(stream.value);
    packed_edges(stream.value);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
