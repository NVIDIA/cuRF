// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** @file
 * @brief Virtual array geometry and channel ordering.
 */
#ifndef CURF_COORDINATES_VIRTUAL_ARRAY_HPP_
#define CURF_COORDINATES_VIRTUAL_ARRAY_HPP_

#include <cstdint>
#include <span>
#include <vector>

#include "curf/abi.hpp"
#include "curf/coordinates/virtual_array.h"
#include "curf/error.hpp"

namespace curf::coordinates {
  using Position = curf_array_position;
}

namespace curf::signal {
  enum class AssemblyPolicy : std::uint32_t {
    omitted = CURF_ASSEMBLY_DEFAULT,
    keep_all = CURF_ASSEMBLY_KEEP_ALL,
    dedup = CURF_ASSEMBLY_DEDUP,
    average = CURF_ASSEMBLY_AVERAGE
  };

  /** Borrows element positions. Keep their storage alive through each call. */
  struct VirtualGeometry {
    std::span<const coordinates::Position> tx, rx;
    AssemblyPolicy policy;

    VirtualGeometry(std::span<const coordinates::Position> tx_positions,
                    std::span<const coordinates::Position> rx_positions,
                    AssemblyPolicy selection = AssemblyPolicy::omitted)
        : tx(tx_positions), rx(rx_positions), policy(selection) {}

    curf_virtual_geometry c_geometry() const noexcept {
      return {tx.data(),
              tx.size(),
              rx.data(),
              rx.size(),
              static_cast<curf_assembly_policy>(policy)};
    }
  };
}  // namespace curf::signal

namespace curf::coordinates {
  struct ArrayGeometry {
    std::vector<Position> positions;
    double wavelength_m;
  };

  inline ArrayGeometry virtual_array(const signal::VirtualGeometry& geometry, double wavelength) {
    check_contract();
    curf_error error = CURF_ERROR_INIT;
    std::uint64_t channels = 0;
    const auto array = geometry.c_geometry();
    auto status = curf_virtual_array(array, wavelength, nullptr, 0, &channels, &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
    ArrayGeometry result{std::vector<Position>(channels), wavelength};
    status =
        curf_virtual_array(array, wavelength, result.positions.data(), channels, &channels, &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
    return result;
  }
  inline ArrayGeometry virtual_array(
      std::span<const Position> tx,
      std::span<const Position> rx,
      double wavelength,
      signal::AssemblyPolicy policy = signal::AssemblyPolicy::omitted) {
    return virtual_array({tx, rx, policy}, wavelength);
  }
}  // namespace curf::coordinates

#endif  // CURF_COORDINATES_VIRTUAL_ARRAY_HPP_
