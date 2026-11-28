// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <curf/contract_validation.hpp>
#include <curf/signal/data.hpp>
namespace curf {
  inline constexpr ContractId kSignalBlockId{3, 1, 0};
  inline constexpr ContractId kComplexRasterBlockId{6, 1, 0};
  inline constexpr ContractId kPulseArrayBlockId{9, 1, 0};
  inline constexpr ContractId kDetectionMapBlockId{10, 1, 0};
  inline constexpr ContractId kDetectionClustersBlockId{11, 1, 0};

  /** Dense rank-3 pulse data at the internal device location. */
  CURF_CONTRACTS_EXPORT Status validate(const PulseArrayBlock& block) noexcept;

  /**
   * Dense rank-3 [channel, pulse, range] pulse data at `location`. Returns
   * not_supported for a payload dtype other than f32, f64, c64 or c128.
   */
  CURF_CONTRACTS_EXPORT Status validate(const PulseArrayBlock& block,
                                        ContractLocation location) noexcept;

  /** Input/result map presence, common shapes, storage and matching precision. */
  CURF_CONTRACTS_EXPORT Status validate(const DetectionMapBlock& block) noexcept;

  /**
   * The detection map at `location`. Returns not_supported for a map dtype
   * other than f32, f64, c64 or c128.
   */
  CURF_CONTRACTS_EXPORT Status validate(const DetectionMapBlock& block,
                                        ContractLocation location) noexcept;

  /** Host cluster rows, counts and physical-axis spacing; not the clustering itself. */
  CURF_CONTRACTS_EXPORT Status validate(const DetectionClustersBlock& block) noexcept;

  /**
   * Signal units, dimensions and dense payload metadata. internal selects the
   * internal unit/dtype conventions; it does not require device memory.
   */
  CURF_CONTRACTS_EXPORT Status validate(const SignalBlock& block, bool internal = true) noexcept;

  /**
   * Composition-time signal description: every numeric field (noise power,
   * noise bandwidth, FD scales, sample rate, quantization step) finite and
   * nonnegative, a finite nonempty gate when enabled, and blank intervals
   * present when counted.
   */
  CURF_CONTRACTS_EXPORT Status validate(const SignalDescription& signal) noexcept;

  /**
   * Collection identity, physical axes, processing and radiometry metadata and
   * payload layout.
   */
  CURF_CONTRACTS_EXPORT Status validate(const ComplexRasterBlock& block) noexcept;

  /**
   * The raster at `location`. Readable host axes, source identities, filter,
   * windows and radiometry maps are checked after their layouts; the complex
   * samples are not read.
   */
  CURF_CONTRACTS_EXPORT Status validate(const ComplexRasterBlock& block,
                                        ContractLocation location) noexcept;
}  // namespace curf
