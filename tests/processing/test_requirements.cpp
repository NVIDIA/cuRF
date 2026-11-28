// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/metadata_regions.hpp"
#include "common/processing/requirements.hpp"
#include "curf/signal/covariance.hpp"
#include "curf/signal/eigensystem.hpp"
#include "curf/signal/snapshot.hpp"
#include "curf/signal/spectral.hpp"
#include "curf/signal/steering.hpp"
#include "tests/processing/requirements_probe.h"

extern "C" curf_status curf_test_requirements(std::int32_t ndim,
                                              const std::int64_t* shape,
                                              std::uint64_t element_bytes,
                                              std::uint64_t alignment,
                                              curf_tensor_requirements* destination,
                                              std::int64_t* shape_storage,
                                              std::uint64_t shape_capacity,
                                              curf_error* error) {
  return curf::detail::guard_call("curf_test_requirements", error, [=] {
    if (ndim < 0 || (ndim > 0 && shape == nullptr)) {
      throw std::invalid_argument("Invalid test query shape");
    }
    const auto axes = ndim == 0 ? std::span<const std::int64_t>{}
                                : std::span(shape, static_cast<std::size_t>(ndim));
    // Synthetic float32 metadata; element_bytes varies only to exercise private arithmetic.
    // A real operation must validate its dtype/element-width relationship before this call.
    const auto prepared = curf::detail::prepare_tensor_requirements({kDLFloat, 32, 1},
                                                                    axes,
                                                                    element_bytes,
                                                                    alignment,
                                                                    destination,
                                                                    shape_storage,
                                                                    shape_capacity);
    prepared.publish();
  });
}

namespace {
  void require(bool condition, const char* message) {
    if (!condition) {
      throw std::runtime_error(message);
    }
  }

  // These queries run in the host-only tier, including on machines without a driver.
  void check_spectral_metadata() {
    std::array<std::int64_t, 2> shape{2, 5};
    DLTensor input{nullptr, {kDLCUDA, 0}, 2, {kDLFloat, 32, 1}, shape.data(), nullptr, 0};
    const auto real =
        curf::signal::range_fft_requirements<float>(input,
                                                    8,
                                                    curf::signal::FftNormalization::backward);
    require(real.shape == std::vector<std::int64_t>{2, 5} && real.storage_bytes == 80,
            "Host-only real-half spectral query changed");
    input.dtype = {kDLComplex, 64, 1};
    const auto complex =
        curf::signal::range_fft_requirements<float>(input,
                                                    8,
                                                    curf::signal::FftNormalization::backward);
    require(complex.shape == std::vector<std::int64_t>{2, 8} && complex.storage_bytes == 128,
            "Host-only complex spectral query changed");
  }

  void check_mimo_metadata() {
    using namespace curf::signal;
    using Index = std::int64_t;
    using curf::coordinates::Position;
    const std::array<Position, 2> positions{{{0, 0, 0}, {1, 0, 0}}};
    constexpr auto policy = AssemblyPolicy::dedup;
    const auto geometry = curf::coordinates::virtual_array(positions, positions, 1.0, policy);
    require(geometry.positions.size() == 3 && geometry.positions[0].x == 0 &&
                geometry.positions[1].x == 1 && geometry.positions[2].x == 2,
            "Host-only virtual array deduplication and position order");

    const TxSchedule schedule(std::array<Index, 2>{1, 0});
    std::array<Index, 2> chronological_shape{8, 1}, selection_shape{2, 2};
    std::array<Index, 4> grouped_shape{2, 2, 4, 1};
    std::array<Index, 3> cube_shape{3, 4, 1};
    constexpr DLDevice device{kDLCUDA, 0};
    constexpr DLDataType complex64{kDLComplex, 64, 1};
    const DLTensor
        chronological{nullptr, device, 2, complex64, chronological_shape.data(), nullptr, 0};
    const DLTensor grouped{nullptr, device, 4, complex64, grouped_shape.data(), nullptr, 0};
    const DLTensor cube{nullptr, device, 3, complex64, cube_shape.data(), nullptr, 0};
    const DLTensor
        selection{nullptr, device, 2, {kDLInt, 64, 1}, selection_shape.data(), nullptr, 0};
    require(
        deinterleave_tdm_requirements<float>(chronological, schedule, 0, 0).shape ==
                std::vector<Index>{2, 4, 1} &&
            interleave_tdm_requirements<float>(grouped, schedule, 0, 2).shape ==
                std::vector<Index>{2, 8, 1} &&
            compensate_tdm_requirements<float>(grouped, schedule, assume_principal_interval, 0, 2)
                    .shape == std::vector<Index>{2, 2, 4, 1},
        "Host-only TDM layout and compensation requirements");
    const auto assembled =
        assemble_virtual_requirements<float>(grouped, {positions, positions, policy}, 0, 1);
    require(assembled.shape == std::vector<Index>{3, 4, 1} && assembled.storage_bytes == 96,
            "Host-only virtual assembly requirements");
    const auto per_item = gather_snapshots_requirements<float>(cube, selection);
    const auto indexed = gather_indexed_snapshots_requirements<float>(cube, selection);
    const auto sparse = gather_tdm_snapshots_requirements<float>(
        grouped,
        selection,
        assume_principal_interval,
        TdmGeometry{positions, positions, schedule, policy});
    for (const auto* result : {&per_item, &indexed, &sparse}) {
      require(result->samples.shape == std::vector<Index>{2, 3, 1} &&
                  result->samples.storage_bytes == 48 &&
                  result->validity.shape == std::vector<Index>{2, 1} &&
                  result->validation_status.shape.empty() &&
                  result->validation_status.storage_bytes == 4,
              "Host-only snapshot requirements");
    }
  }

  void check_eigensystem_metadata() {
    using namespace curf::signal;
    using Index = std::int64_t;
    constexpr DLDevice device{kDLCUDA, 0};
    std::array<Index, 4> shape{3, 0, 5, 5};
    Index batch = 3;
    const DLTensor matrix{nullptr, device, 4, {kDLComplex, 128, 1}, shape.data(), nullptr, 0};
    const DLTensor rows{nullptr, device, 1, {kDLInt, 64, 1}, &batch, nullptr, 0};
    const auto eig = covariance_eigendecompose_requirements<double>(matrix, false, rows);
    require(eig.eigenvalues.shape == std::vector<Index>{3, 0, 5} && !eig.eigenvectors &&
                eig.status.shape == std::vector<Index>{3, 0} && eig.row_count_status &&
                eig.row_count_status->storage_bytes == 12,
            "Driverless values-only eigenpair requirements at zero row capacity");
    const DLTensor values{nullptr, device, 3, {kDLFloat, 64, 1}, shape.data(), nullptr, 0};
    const auto eft = estimate_num_sources_eft_requirements<double>(values, Index{64}, rows);
    require(eft.num_sources.shape == std::vector<Index>{3, 0} && eft.row_count_status &&
                eft.row_count_status->shape == std::vector<Index>{3},
            "Driverless EFT requirements preserve collection status");
  }

  void check_covariance_metadata() {
    using namespace curf::signal;
    using Index = std::int64_t;
    constexpr DLDevice device{kDLCUDA, 0};
    std::array<Index, 4> shape{3, 0, 5, 7};
    std::array<Index, 3> mask_shape{3, 0, 7};
    Index batches = 3;
    const DLTensor x{nullptr, device, 4, {kDLComplex, 128, 1}, shape.data(), nullptr, 0};
    const DLTensor m{nullptr, device, 3, {kDLBool, 8, 1}, mask_shape.data(), nullptr, 0};
    const DLTensor counts{nullptr, device, 1, {kDLInt, 64, 1}, &batches, nullptr, 0};
    const auto sizes = covariance_requirements<double>(x, &m, counts);
    require(sizes.output.shape == std::vector<Index>{3, 0, 5, 5} && !sizes.output.storage_bytes &&
                sizes.look_counts->shape == std::vector<Index>{3, 0} &&
                sizes.row_status->shape == std::vector<Index>{3} &&
                sizes.row_status->storage_bytes == 12,
            "Driverless masked covariance sizing retains row status at zero capacity");
    const auto unmasked = covariance_requirements<double>(x, nullptr, nullptr);
    require(!unmasked.look_counts && !unmasked.row_status,
            "Absent covariance side outputs are represented by nullopt");
    const DLTensor matrices{nullptr, device, 4, {kDLComplex, 128, 1}, shape.data(), nullptr, 0};
    shape.back() = 5;
    const auto conditioning = diagonal_load_relative_requirements<double>(matrices, &counts, .1);
    require(conditioning.validation_status &&
                conditioning.validation_status->shape == std::vector<Index>{3},
            "Counted conditioning reports shared validation-status requirements");
    curf_covariance_requirements_result record{};
    require(curf_covariance_requirements(&x, nullptr, 1, nullptr, &record, nullptr, 0, nullptr) ==
                    CURF_SUCCESS &&
                record.flags == CURF_COVARIANCE_HAS_LOOK_COUNTS,
            "C covariance requirements explicitly flag a requested count");
    bool named = false;
    try {
      (void)covariance_requirements<float>(x);
    } catch (const curf::Error& error) {
      named = std::string_view(error.diagnostic().operation) == "curf_covariance_requirements";
    }
    require(named, "C++ precision diagnostic identifies the invoked operation");
  }

  void check_steering_metadata() {
    using namespace curf::coordinates;
    using curf::signal::steering_vectors_requirements;
    using Index = std::int64_t;
    const auto array = uniform_rectangular(3, 4, .25, .5, 1, {2, 4, -7});
    require(array.positions[2].y == 4.5 && array.positions[3].z == -6.5,
            "Y-fast rectangular builder");
    const auto aperture = classify_aperture(array);
    require(aperture.kind == ApertureKind::ura && aperture.first_count == 3 &&
                aperture.second_count == 4 && aperture.first_step_m.y == .25,
            "Filled aperture");
    const auto centered = center_array(array);
    require(centered.positions.front().x == 0 && centered.positions.front().y == -.25 &&
                centered.positions.back().z == .75,
            "Explicit centering");
    const auto default_origin = uniform_linear(3, .5, {.6, .8, 0}, .125);
    const auto zero_origin = uniform_linear(3, .5, {.6, .8, 0}, {}, .125);
    require(default_origin.wavelength_m == zero_origin.wavelength_m &&
                std::equal(
                    default_origin.positions.begin(),
                    default_origin.positions.end(),
                    zero_origin.positions.begin(),
                    zero_origin.positions.end(),
                    [](Position a, Position b) { return a.x == b.x && a.y == b.y && a.z == b.z; }),
            "Four-argument ULA builder forwards a zero origin");

    const auto diagonal = uniform_linear(3, .5, {.6, .8, 0}, {1, 2, 3}, 1);
    require(classify_aperture(diagonal).kind == ApertureKind::ula, "Rotated line eligibility");
    const std::array<Index, 2> left{0, 1}, right{1, 2}, bad{2, 0};
    const auto shift = validate_array_shift(diagonal, left, right);
    require(std::abs(shift.x - .3) < 1e-12 && std::abs(shift.y - .4) < 1e-12,
            "Oblique translation");
    require(curf_validate_array_shift(array_view(diagonal),
                                      left.data(),
                                      bad.data(),
                                      2,
                                      nullptr,
                                      nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Reject invalid shift arguments");
    auto sentinel = shift;
    require(curf_validate_array_shift(array_view(diagonal),
                                      left.data(),
                                      bad.data(),
                                      2,
                                      &sentinel,
                                      nullptr) == CURF_ERROR_INVALID_ARGUMENT &&
                sentinel.x == shift.x,
            "Reject unequal physical shifts without publishing");
    const std::array<Index, 2> repeated{1, 1};
    std::uint64_t count = 101;
    require(curf_select_uniform_subarray(array_view(array),
                                         repeated.data(),
                                         2,
                                         2,
                                         nullptr,
                                         nullptr,
                                         0,
                                         &count,
                                         nullptr) == CURF_ERROR_INVALID_ARGUMENT &&
                count == 101,
            "Reject duplicate selected channels");

    const AngleConvention enu{curf_angle_convention{CURF_ANGLE_GEODETIC_ENU, 0, 0, 0, 0}};
    const auto north = angles_to_direction(0, 0, enu);
    const auto east = angles_to_direction(std::numbers::pi / 2, 0, enu);
    require(north.y == 1 && east.x == 1 &&
                direction_to_angles({1, 0, 0}, enu)[0] == std::numbers::pi / 2,
            "Compass ENU cardinal axes");
    const auto quarter = std::numbers::pi / 2;
    const auto canonical_left = angles_to_direction(quarter, 0);
    const auto ned_right = angles_to_direction(
        quarter,
        0,
        AngleConvention{curf_angle_convention{CURF_ANGLE_GEODETIC_NED, 0, 0, 0, 0}});
    const auto ned_down = angles_to_direction(
        0,
        quarter,
        AngleConvention{curf_angle_convention{CURF_ANGLE_AEROSPACE_NED, 0, 0, 0, 0}});
    const auto zenith = angles_to_direction(
        0,
        0,
        AngleConvention{curf_angle_convention{CURF_ANGLE_PHYSICS_SPHERICAL, 0, 0, 0, 0}});
    const auto custom =
        angles_to_direction(0,
                            0,
                            AngleConvention{curf_angle_convention{CURF_ANGLE_CUSTOM, -2, 1, 3, 0}});
    require(canonical_left.y == 1 && ned_right.y == -1 && ned_down.z == -1 && zenith.z == 1 &&
                custom.y == -1,
            "Independent angular axes and elevation signs");
    auto repeated_line = diagonal;
    repeated_line.positions.insert(repeated_line.positions.begin() + 1, diagonal.positions[0]);
    const auto unique = select_uniform_subarray(repeated_line, 3);
    require(unique.indices == std::vector<Index>{0, 2, 3},
            "Automatic rotated ULA keeps the earliest coincident channel");
    require(classify_aperture(array).canonical_order, "Y-fast rectangular builder is canonical");
    auto shuffled = array;
    std::swap(shuffled.positions[0], shuffled.positions[1]);
    require(!classify_aperture(shuffled).canonical_order, "Permuted aperture order is reported");
    require(curf_angle_convention_validate({CURF_ANGLE_CUSTOM, 1, 1, 3, 0}, nullptr) ==
                CURF_ERROR_INVALID_ARGUMENT,
            "Custom angle frame validation rejects repeated axes");
    const std::array<Index, 3> reversed{2, 1, 0};
    const auto selection = select_uniform_subarray(diagonal, reversed, 3);
    require(selection.indices == std::vector<Index>{0, 1, 2},
            "Explicit selection returns lattice order");
    for (std::uint32_t preset = CURF_ANGLE_RADAR_BORESIGHT; preset <= CURF_ANGLE_CUSTOM; ++preset) {
      const AngleConvention convention{static_cast<AnglePreset>(preset), -2, 1, 3, 0};
      const auto direction = angles_to_direction(.3, .7, convention);
      const auto angles = direction_to_angles(direction, convention);
      require(std::abs(angles[0] - .3) < 1e-12 && std::abs(angles[1] - .7) < 1e-12,
              "Angle preset round trip");
    }
    const AngleConvention cosine{AnglePreset::direction_cosine};
    const auto scan = scan_directions(std::array{0., 1.}, std::array{0., .5, 1.}, cosine);
    require(
        scan.validity == std::vector<std::uint8_t>{1, 1, 1, 1, 0, 0} && scan.directions[1].z == .5,
        "Visible disk and azimuth-major scan");
    const double above_one = std::nextafter(1., 2.);
    const auto endpoints =
        scan_directions(std::array{0., above_one}, std::array{0., -above_one}, cosine);
    const auto az_endpoint = angles_to_direction(above_one, 0., cosine);
    const auto el_endpoint = angles_to_direction(0., -above_one, cosine);
    require(endpoints.validity == std::vector<std::uint8_t>{1, 1, 1, 0} &&
                endpoints.directions[1].x == el_endpoint.x &&
                endpoints.directions[1].z == el_endpoint.z &&
                endpoints.directions[2].x == az_endpoint.x &&
                endpoints.directions[2].y == az_endpoint.y,
            "Direction-cosine scan endpoints use the scalar tolerance");
    constexpr double outside_disk = 1.000001, zero = 0;
    std::uint64_t scan_count = 99;
    require(curf_scan_directions(&outside_disk,
                                 1,
                                 &zero,
                                 1,
                                 cosine.c_record(),
                                 nullptr,
                                 nullptr,
                                 0,
                                 &scan_count,
                                 nullptr) == CURF_ERROR_INVALID_ARGUMENT &&
                curf_scan_directions(&zero,
                                     1,
                                     &outside_disk,
                                     1,
                                     cosine.c_record(),
                                     nullptr,
                                     nullptr,
                                     0,
                                     &scan_count,
                                     nullptr) == CURF_ERROR_INVALID_ARGUMENT &&
                scan_count == 99,
            "Direction-cosine scan rejects out-of-range axes during sizing");
    std::array<Index, 2> shape{5, 3};
    const DLTensor input{nullptr, {kDLCUDA, 0}, 2, {kDLFloat, 32, 1}, shape.data(), nullptr, 0};
    const auto size = steering_vectors_requirements<float>(array, input);
    require(size.steering.shape == std::vector<Index>{5, 12} &&
                size.steering.storage_bytes == 480 && size.validity.shape == std::vector<Index>{5},
            "Driverless steering requirements");

    const ArrayGeometry off_lattice{{{0, 0, 0}, {0, .5, 0}, {0, 1, 0}, {0, 1.5, 0}, {0, 1.6, 0}},
                                    1};
    require(select_uniform_subarray(off_lattice, 4).indices == std::vector<Index>{0, 1, 2, 3},
            "Uniform line survives a non-lattice auxiliary point");
    const ArrayGeometry coprime{{{0, 0, 0}, {0, 2, 0}, {0, 3, 0}, {0, 4, 0}, {0, 6, 0}}, 1};
    require(select_uniform_subarray(coprime, 2).indices == std::vector<Index>{0, 1, 3, 4},
            "Coprime geometry searches pitches beyond the common lattice step");

    const ArrayGeometry loose_plane{{{0, 0, 0}, {0, 1, 0}, {0, 2, .00005}, {0, 3, 0}, {100, 0, 0}},
                                    1};
    const auto verified = select_uniform_subarray(loose_plane, 2);
    require(verified.indices == std::vector<Index>{0, 1} &&
                classify_aperture(verified.geometry).canonical_order,
            "A remote point cannot loosen the selected aperture's tolerance");

    ArrayGeometry tie{
        {{0, 0, 0}, {0, 1, 0}, {0, 2, 0}, {0, 3, 0}, {0, 5, 1}, {0, 6, 1}, {0, 5, 2}, {0, 6, 2}},
        1};
    for (int orientation = 0; orientation < 2; ++orientation) {
      const auto selected = select_uniform_subarray(tie, 4);
      require(selected.indices.size() == 4 &&
                  classify_aperture(selected.geometry).kind == ApertureKind::ura,
              "Equal-sized rectangle beats a line on either axis");
      for (auto& p : tie.positions) std::swap(p.y, p.z);
    }

    for (const auto& [ny, nz] : {std::pair{12, 16}, std::pair{32, 32}}) {
      const auto tx = uniform_linear(nz, .25, {0, 0, 1}, {}, 1);
      const auto rx = uniform_linear(ny, .25, {0, 1, 0}, {}, 1);
      auto large =
          virtual_array({tx.positions, rx.positions, curf::signal::AssemblyPolicy::keep_all}, 1);
      const auto expected = large.positions.size();
      large.positions.push_back(large.positions.front());
      large.positions.push_back({0, .19, .13});
      large.positions.push_back({.25, .25, .25});
      const auto selected = select_uniform_subarray(large, 2);
      require(selected.indices.size() == expected && selected.indices.front() == 0 &&
                  classify_aperture(selected.geometry).kind == ApertureKind::ura,
              "Large virtual plane survives outliers and a coincident channel");
    }

    // Independent exhaustive search over origins, pitches and extents.
    for (unsigned holes = 0; holes < 64; ++holes) {
      ArrayGeometry subset{{}, 1};
      Index channel[3][4];
      for (int y = 0; y < 3; ++y)
        for (int z = 0; z < 4; ++z) {
          const bool filled = y == 0 || z == 0 || !(holes & (1u << ((y - 1) * 3 + z - 1)));
          channel[y][z] = -1;
          if (filled) {
            channel[y][z] = static_cast<Index>(subset.positions.size());
            subset.positions.push_back(array.positions[z * 3 + y]);
          }
        }
      std::vector<Index> best;
      bool planar = false;
      for (int y = 0; y < 3; ++y)
        for (int z = 0; z < 4; ++z)
          for (int dy = 1; dy < 3; ++dy)
            for (int dz = 1; dz < 4; ++dz)
              for (int h = 1; y + (h - 1) * dy < 3; ++h)
                for (int w = 1; z + (w - 1) * dz < 4; ++w) {
                  std::vector<Index> current;
                  for (int col = 0; col < w; ++col)
                    for (int row = 0; row < h; ++row)
                      current.push_back(channel[y + row * dy][z + col * dz]);
                  const bool rectangle = h > 1 && w > 1;
                  if (std::find(current.begin(), current.end(), -1) != current.end()) continue;
                  if (current.size() > best.size() ||
                      (current.size() == best.size() &&
                       (rectangle > planar || (rectangle == planar && current < best)))) {
                    best = std::move(current);
                    planar = rectangle;
                  }
                }
      require(select_uniform_subarray(subset, 2).indices == best,
              "Sublattice selection matches the exhaustive pitch and tie oracle");
    }
  }

  void check_spectral_stride_admission() {
    std::array<std::int64_t, 2> shape{3, 2};
    std::array<std::int64_t, 2> strides{2, 3};
    DLTensor input{nullptr, {kDLCUDA, 0}, 2, {kDLComplex, 64, 1}, shape.data(), strides.data(), 0};
    std::array<std::int64_t, 2> output_shape{99, 99};
    curf_tensor_requirements required{};
    required.storage_bytes = 123;
    const auto query = [&] {
      return curf_range_fft_requirements(&input,
                                         nullptr,
                                         &required,
                                         output_shape.data(),
                                         2,
                                         0,
                                         nullptr,
                                         CURF_FFT_BACKWARD,
                                         nullptr);
    };
    require(query() == CURF_ERROR_INVALID_ARGUMENT && required.storage_bytes == 123 &&
                output_shape == std::array<std::int64_t, 2>{99, 99},
            "Interleaved injective layout bypassed the documented separation rule");
    for (const auto accepted : {std::array<std::int64_t, 2>{2, 1},
                                std::array<std::int64_t, 2>{1, 3},
                                std::array<std::int64_t, 2>{5, 2}}) {
      strides = accepted;
      require(query() == CURF_SUCCESS && required.storage_bytes == 48 && output_shape == shape,
              "Separated compact/permuted/pitched spectral layout was rejected");
    }
  }

  void check_additional_metadata() {
    const std::array<std::int64_t, 2> axes{2, 3};
    curf_tensor_requirements record{};
    std::array<std::int64_t, 3> output{-11, -11, -11};
    for (const bool record_overlap : {true, false}) {
      const auto input = record_overlap
                             ? curf::detail::metadata_region_for(std::span(&record, 1))
                             : curf::detail::metadata_region_for(std::span(output).first(1));
      bool rejected = false;
      try {
        const auto prepared = curf::detail::prepare_tensor_requirements({kDLFloat, 32, 1},
                                                                        axes,
                                                                        4,
                                                                        4,
                                                                        &record,
                                                                        output.data(),
                                                                        output.size(),
                                                                        std::span(&input, 1));
        prepared.publish();
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      require(rejected && record.ndim == 0 && record.storage_bytes == 0 && output[0] == -11,
              "Additional borrowed metadata overlap was not preserved");
    }
    const auto input = curf::detail::metadata_region_for(std::span<const std::int64_t>(axes));
    const auto prepared = curf::detail::prepare_tensor_requirements({kDLFloat, 32, 1},
                                                                    axes,
                                                                    4,
                                                                    4,
                                                                    &record,
                                                                    output.data(),
                                                                    output.size(),
                                                                    std::span(&input, 1));
    require(record.ndim == 0 && output[0] == -11, "Preparation published prematurely");
    prepared.publish();
    require(record.ndim == 2 && record.storage_bytes == 24 && output[0] == 2 && output[1] == 3 &&
                output[2] == -11,
            "Prepared publication failed");
  }
}  // namespace

extern "C" int curf_test_requirements_oracle(const char* path) {
  try {
    check_additional_metadata();
    check_spectral_metadata();
    check_spectral_stride_admission();
    check_mimo_metadata();
    check_steering_metadata();
    check_covariance_metadata();
    check_eigensystem_metadata();
    std::ifstream input(path);
    std::size_t count = 0;
    require(static_cast<bool>(input >> count) && count > 0, "Missing requirements fixtures");
    std::array<std::size_t, 3> outcomes{};
    for (std::size_t index = 0; index < count; ++index) {
      int expected = -1;
      std::size_t rank = 0;
      std::uint64_t element_bytes = 0;
      std::uint64_t expected_bytes = 0;
      require(static_cast<bool>(input >> expected >> rank >> element_bytes >> expected_bytes) &&
                  rank <= 64,
              "Malformed requirements fixture");
      std::vector<std::int64_t> shape(rank);
      for (auto& extent : shape) {
        require(static_cast<bool>(input >> extent), "Missing requirements extent");
      }
      int observed = 0;
      std::uint64_t bytes = 0;
      try {
        bytes = curf::detail::compact_storage_bytes(shape, element_bytes);
      } catch (const std::invalid_argument&) {
        observed = 1;
      } catch (const std::out_of_range&) {
        observed = 2;
      }
      require(observed == expected && (observed != 0 || bytes == expected_bytes),
              "Compact allocation size disagreed with independent integer oracle");
      ++outcomes.at(static_cast<std::size_t>(observed));
    }
    input >> std::ws;
    require(input.eof() && outcomes[0] > 0 && outcomes[1] > 0 && outcomes[2] > 0,
            "Unexpected fixtures or missing outcome class");
    std::cout << count << " independent requirements size checks passed (valid/invalid/overflow: "
              << outcomes[0] << '/' << outcomes[1] << '/' << outcomes[2] << ")\n";
    return 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 0;
  }
}
