// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The layer format on disk: a directory with the manifest
 * layers.json, one raw little-endian row-major [ny, nx] file per layer and instances.bin, raw
 * little-endian rows in the manifest's column order. Import and export run at prepare; the
 * host does only file I/O and the copies, and imported values are checked on the device.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <curf/core/status.hpp>
#include <curf_internal/json.hpp>
#include <string>

#include "layers/layer_set.hpp"

namespace curf::terrain {
  using internal::JsonValue;

  inline constexpr char kManifestFormat[] = "curf.terrain.layers";
  inline constexpr int kManifestVersion = 1;
  inline constexpr char kManifestFile[] = "layers.json";
  inline constexpr char kInstancesFile[] = "instances.bin";

  // True when `directory` holds a manifest file; an early check before prepare.
  bool has_manifest(const std::string& directory) noexcept;

  /**
   * Replaces layers by name from the directory: any subset of the catalog, each used as is,
   * and the instance table when the manifest lists one. The manifest's format, version and grid
   * must equal the layer set's exactly, and each layer's dtype and units the catalog's; a
   * different georeference is logged as a warning and the layer set's is kept. Each replaced
   * layer is marked imported. invalid_argument when the content
   * does not match or a value breaks its layer's rule (layer_checks.hpp); io_error when a file
   * cannot be read. The detail goes to the log. Uses `stream` and waits on it. The soil layers'
   * values are not checked here: their rule depends on the final land cover.
   */
  Status import_layers(const std::string& directory,
                       LayerSet& layers,
                       cudaStream_t stream) noexcept;

  /**
   * After generation: refuses an imported soil layer with a value outside the soil prior on a
   * cell whose final land cover is not road. invalid_argument with the detail in
   * the log. Uses `stream` and waits on it.
   */
  Status check_imported_soil(const std::string& directory,
                             const LayerSet& layers,
                             cudaStream_t stream) noexcept;

  /**
   * Writes every layer, the instance table and the manifest (last) into `directory`, created
   * when missing; files of the same names are replaced. `generator` becomes the manifest's
   * "generator" entry. Waits on `stream` before reading the device. io_error when a file cannot
   * be written.
   */
  Status export_layers(const std::string& directory,
                       const LayerSet& layers,
                       const JsonValue& generator,
                       cudaStream_t stream) noexcept;
}  // namespace curf::terrain
