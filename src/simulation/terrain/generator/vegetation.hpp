// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The vegetation stage of the generator: the
 * instance table from the placement processes, stamped into the canopy layers.
 */
#pragma once

#include <curf/core/status.hpp>

#include "generator/generator.hpp"
#include "generator/land_cover_scratch.hpp"
#include "layers/layer_set.hpp"
#include "model/surface_params.hpp"

namespace curf::terrain {
  /**
   * Places the vegetation instances (unless LayerSet::instances_imported) and stamps the
   * instance table into canopy_top, canopy_base, canopy_density, canopy_template and
   * canopy_gain (each unless imported; an import of the other canopy layers without
   * canopy_gain gets the gain stamped from the instance table). Needs the final elevation and
   * land_cover layers and the land-cover scratch of the same generation. Placement processes
   * (process_id):
   * - stand (0): Poisson-disk trees on stand-interior forest cells, d >= stand_spacing
   *   (R_i + R_j), broadleaf or conifer by class, heights from a field correlated at
   *   height_correlation_m;
   * - stand edge (1): a denser mix of shrubs and smaller trees on the stand edge zone;
   * - hedgerow (2): shrub-hedge segments along parcel boundaries with gap_fraction, and
   *   occasional small broadleaf trees;
   * - isolated (3): tree copses, solitary trees and shrub clumps of a Thomas cluster process
   *   over bare soil, grass and crop, isolated_trees_per_km2 trees per km^2 of that area;
   * - riparian (4): trees and shrubs on bare soil, grass and crop near water, denser at the
   *   bank.
   * No stem is on a water, road or shrub-class cell (the shrub class's sigma0 holds its own
   * vegetation). The same parameters and seed give a bit-identical table and canopy
   * layers (on one GPU architecture and cuFFT version, generator.hpp). Canopy heights are
   * above the cell's own ground: canopy_top is the highest crown top over the cell,
   * canopy_base the lowest crown base (clamped at the ground), canopy_template the template of
   * the crown whose top wins (ties: the lowest table row) and canopy_density the fraction of
   * the cell under the union of crowns. canopy_gain is the winning crown's unit-mean
   * brightness factor: a per-tree lognormal of templates.foliage_variation.tree_db times a
   * clump lognormal of clump_db from the tree's value noise on a clump_scale_m lattice; 1
   * where no crown, and everywhere when templates.variations is false. Broadleaf and conifer
   * crown diameters are the J17 nominal times templates.crown_scale, which the stand
   * spacing and the stem diameter follow. Work is enqueued on context.stream; the call
   * synchronizes the stream once to size the table.
   */
  Status generate_vegetation(const SurfaceParams& params,
                             LayerSet& layers,
                             const LandCoverScratch& scratch,
                             const GenerationContext& context) noexcept;
}  // namespace curf::terrain
