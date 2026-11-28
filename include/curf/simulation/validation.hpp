// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <curf/contract_validation.hpp>
#include <curf/simulation/data.hpp>
namespace curf {
  inline constexpr ContractId kPulseBlockId{1, 1, 0};
  inline constexpr ContractId kCarrierBatchId{2, 1, 0};
  inline constexpr ContractId kTruthRecordId{4, 1, 0};
  inline constexpr ContractId kSceneSnapshotId{5, 1, 0};

  /** Carrier layouts, applied factors and optional spectral/geometry fields. */
  CURF_CONTRACTS_EXPORT Status validate(const CarrierBatch& block) noexcept;

  /** Host pulse rows and derived caches; cache values are not compared to the host rows. */
  CURF_CONTRACTS_EXPORT Status validate(const PulseBlock& block) noexcept;

  /**
   * Carrier batch at `location`: CUDA arrays on one device internally, pinned
   * arrays for a host export. Returns not_supported for a host export with
   * nested spectra.
   */
  CURF_CONTRACTS_EXPORT Status validate(const CarrierBatch& block,
                                        ContractLocation location) noexcept;

  /** Pulse block at `location`; payload arrays are CUDA or pinned to match. */
  CURF_CONTRACTS_EXPORT Status validate(const PulseBlock& block,
                                        ContractLocation location) noexcept;

  /** Host curve descriptors and CUDA table metadata, without reading table values. */
  CURF_CONTRACTS_EXPORT Status validate(const SpectralCurveStore& store) noexcept;

  /** Accept an entirely empty owner or all five fields nonnull; invokes no callback. */
  CURF_CONTRACTS_EXPORT Status validate(const ContractOwner& owner) noexcept;

  /** Require the spectral store and owner together, then validate both. */
  CURF_CONTRACTS_EXPORT Status validate(const SpectralCurveBinding& binding) noexcept;

  /**
   * Truth groups (tracks, energy, point targets, provenance): each is either
   * entirely absent or fully present in host memory with consistent row counts.
   */
  CURF_CONTRACTS_EXPORT Status validate(const TruthRecord& block) noexcept;

  /**
   * Scene frame, host instance rows and cloud descriptors, each cloud's CUDA
   * array layouts on one device, and optional material byte rows. CUDA arrays
   * are described, not read.
   */
  CURF_CONTRACTS_EXPORT Status validate(const SceneSnapshot& scene) noexcept;
}  // namespace curf
