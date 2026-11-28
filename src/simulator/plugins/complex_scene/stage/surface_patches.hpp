// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The surface of scene_sbr: the bound surface model (a spectral sea, or a static
 *        surface such as a land model), its materials, the patches of its label lattice
 *        placed at each discovery anchor, and their vertices at any transmission (sampled on
 *        the device, linear between update keys).
 */
#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf_internal/device_buffer.hpp>
#include <string>
#include <vector>

#include "sbr/sbr.hpp"
#include "stage/models.hpp"
#include "stage/sbr_anchors.hpp"
#include "surface/sea_film.hpp"
#include "surface/sea_film_table.hpp"
#include "surface/surface_plan.hpp"
#include "surface/surface_sampling.hpp"

namespace curf::complex_scene {

  // The scene_sbr `surface_patch` block. update_s 0 (unset) means T_min / 50; given is
  // true when the block is present. The default material's sea water must lie in the
  // Meissner-Wentz model's validity, -2..29 deg C and 0..40 psu. foam_void_fraction, in (0, 1),
  // is the foam's air fraction, required with a surface that provides foam coverage (a wake);
  // 0 when unset.
  struct SurfacePatchSettings {
    double spacing_m = 0.5;
    double max_extent_m = 2000.0;
    double update_s = 0.0;
    double temperature_c = 15.0;
    double salinity_psu = 35.0;
    double foam_void_fraction = 0.0;
    bool ament = false;
    bool sample_every_pulse = false;
    bool spacing_given = false;    // spacing_m set: it overrides the model's preferred spacing
    bool sea_water_given = false;  // sea_temperature_c or salinity_psu set
    bool given = false;

    SurfacePatchSettings() = default;
    // Throws ParamError on an invalid block.
    explicit SurfacePatchSettings(const Params& params);
  };

  // The surface of one TX row or discovery anchor: anchor slot `anchor` (whose patches it
  // uses) at time_s (seconds after the collection epoch).
  struct SurfaceRequest {
    std::size_t anchor;
    double time_s;
  };

  /**
   * The surface patches of scene_sbr: their placement at each anchor, their vertices at any
   * request, and their materials.
   *
   * Placement (plan), per anchor and per cluster of meshes (sphere_clusters, over the
   * anchor's interval):
   *   - The meshes' footprint from the anchor to the next one is extended toward the radar by
   *     (top - h + s) / tan(psi_eff), psi_eff = max(psi - 2 g, psi kGrazingFloorFraction),
   *     with psi the lowest grazing over the reference height h of the interval and
   *     top = max(z_top, h).
   *   - It is grown on both sides across the radar direction by 2 g (top - h + s) and by a
   *     margin of 2 spacings + s on every side.
   *   - Overlapping rectangles are merged into their union, snapped to the lattice and cut to
   *     max_extent_m on the radar side.
   *   - The calm rectangle (footprint + (top - h) / tan psi toward the radar, grown the same
   *     way) must fit max_extent_m, or plan refuses, so the cut never trims it.
   *
   * A spectral surface (a sea: orbital velocity and spectral moments) has h = 0,
   * s = 4 sigma_eta and g = kSlopeSigmas s_rms, s_rms the resolved slope, and its patches are
   * planned once.
   *
   * A static surface (elevation without orbital velocity, spectral moments not_supported)
   * takes its heights from each patch's own vertices: h and s the middle and half span of
   * their elevations, g the steepest triangle, and the least-squares plane with its residual
   * s_r and residual slope g_r. So its plan repeats until no patch changes:
   *   - sample the patches and plan from their heights;
   *   - unite each patch with what that plan asks;
   *   - merge boxes that share a cell and cut each side to max_extent_m on the radar side.
   * A flat patch keeps the rule above; any other is planned against its fitted plane
   * (static_patch_rectangle), so a planar tilt is not counted as height span or slope. A
   * static patch also reaches (ground - z_low) / tan(psi_eff) toward the radar, ground the
   * highest surface elevation over the cluster's footprint, so it hides the meshes' parts
   * below the surface. Once the plan has settled, each patch is united with its clusters'
   * horizon reach H (the farthest surface point toward the radar that can block a line of
   * sight from the cluster's lowest point, found once per cluster by sampling the surface),
   * then merged and cut again, so terrain in front of a mesh hides it. That reach is
   * occluder geometry only: it never feeds a patch's planned heights.
   *
   * A request's vertices: with sample_every_pulse the surface sampled at its time; otherwise
   * the samples at the update keys t0 + k update_s around it (t0 the first transmission),
   * linear in between; a still resolved sea or a static surface is sampled once, at t0, with
   * zero velocity for a static one. Every value depends on the anchor and the time only. Every
   * sample() call's anchor has z = 0; the reference height only places the vertices.
   *
   * Materials: without ISurfaceReflectivity every surface face is the default material (sea
   * water at the carrier and the sub-grid roughness, 0 for a static surface). With it, the
   * model's material at the center of every covered lattice cell, evaluated once at
   * prepare_materials, deduplicated on the device into a table indexed per lattice cell.
   */
  class SurfacePatches {
   public:
    // The share of the grazing angle the slope rule keeps at least, and the slope sigmas.
    static constexpr double kGrazingFloorFraction = kPatchGrazingFloorFraction;
    static constexpr double kSlopeSigmas = 2.0;
    // Refinement levels of partly blocked cells in paths with a surface face: a 0.5 m cell
    // is decided down to 1/128 of its size (SbrEvaluationControls::blockage_levels).
    static constexpr int kBlockageLevels = 7;
    // The most plan passes of a static surface before plan refuses (work_limit).
    static constexpr int kStaticPlanPasses = 32;

    SurfacePatches() = default;
    SurfacePatches(const SurfacePatches&) = delete;
    SurfacePatches& operator=(const SurfacePatches&) = delete;

    void configure(const SurfacePatchSettings& settings) noexcept { settings_ = settings; }
    // The bound surface, or null for none. invalid_argument without elevation. The wake's film,
    // bubble and foam fields are sampled when the surface provides them; foam needs
    // foam_void_fraction.
    Status bind(IEnvironmentModel* surface) noexcept;
    bool present() const noexcept { return surface_ != nullptr; }
    const IEnvironmentModel* model() const noexcept { return surface_; }
    const SurfacePatchSettings& settings() const noexcept { return settings_; }

    // The surface's kind and statistics on stream (spectral moments, waited for), the default
    // material at carrier_hz, and the defaults that follow from the highest resolved
    // wavenumber present.
    Status prepare(const RunContext& run, double carrier_hz, cudaStream_t stream) noexcept;
    double k_max_rad_m() const noexcept;
    // Whether the surface is static (no orbital velocity, no spectrum); after prepare.
    // Whether the surface has resolved waves (elevation variance below k_max).
    bool moving() const noexcept { return k_top_rad_m_ > 0.0; }
    // T_min: 2 pi / omega(k_top) on the deep-water dispersion relation, k_top the
    // highest wavenumber below k_max that holds elevation variance; infinite for a still
    // resolved sea or a static surface.
    double shortest_period_s() const noexcept;
    // T_min / 40, or 0 (no time rule) for a still resolved sea or a static surface.
    double default_anchor_max_s() const noexcept;
    double sigma_h_m() const noexcept { return sigma_h_m_; }
    std::complex<double> permittivity() const noexcept { return permittivity_; }
    // The default material (table entry 0).
    PoSurface surface() const noexcept;
    // The wake's film on the surface faces (device tables after reserve); elasticity_count 0
    // when the surface provides none of its fields.
    SeaFilmView film_view() const noexcept;

    // The patches of every anchor (look indices into looks, ascending), the run's lattice
    // box with first_face, their memory bounds and those of the materials. work_limit when a
    // calm rectangle exceeds max_extent_m, a static plan does not settle or the faces exceed
    // 2^31; invalid_argument when a static patch's samples are not finite. A static surface
    // is sampled on stream.
    Status plan(const CollectionLooks& looks,
                const std::vector<std::int64_t>& anchors,
                const std::vector<const MeshModel*>& meshes,
                std::int32_t first_face,
                cudaStream_t stream) noexcept;
    // Upper bounds from plan: the device bytes one TX row's surface holds (its surface
    // GAS and float vertices and indices, its vertices and velocities, two sample keys and
    // their inputs), the device and host bytes discovery holds for the largest anchor's
    // surface, and the fixed device and host bytes of the materials (none without
    // ISurfaceReflectivity).
    std::size_t row_device_bytes() const noexcept { return row_device_bytes_; }
    std::size_t discovery_device_bytes() const noexcept { return discovery_device_bytes_; }
    std::size_t discovery_host_bytes() const noexcept { return discovery_host_bytes_; }
    std::size_t material_device_bytes() const noexcept { return material_device_bytes_; }
    std::size_t material_host_bytes() const noexcept { return material_host_bytes_; }
    // shadow_ray_offset_m of the largest patch (its sides and +-s) (plan).
    double patch_offset_m() const noexcept { return patch_offset_m_; }
    // The surface's sample capacity for blocks of up to maximum_rows rows (after plan), over the
    // run's lattice box. With the wake's film it also samples the surface's wind once, at
    // the scene origin and the first transmission, and builds the sigma_h(E) table (waited
    // for); a surface without wind has no short waves to damp, so its table is sigma_h(0)
    // alone.
    Status reserve(std::int32_t maximum_rows, cudaStream_t stream) noexcept;
    // With ISurfaceReflectivity, after plan: the material of every covered lattice cell in
    // one reflectivity() call at the run's carrier, its table and per-cell index (waited
    // for). invalid_argument for a nonfinite or active material or a negative rms height,
    // naming the cell.
    Status prepare_materials(cudaStream_t stream) noexcept;
    // The device material table and per-lattice-cell index (null without
    // ISurfaceReflectivity).
    const PoSurface* material_table() const noexcept;
    const std::uint32_t* cell_materials() const noexcept;

    const SurfaceLattice& lattice() const noexcept { return lattice_; }
    std::uint32_t patches_per_anchor() const noexcept { return patches_per_anchor_; }
    // The anchor slot whose patches look `look` uses: the last anchor at or before it.
    std::size_t anchor_of(std::int64_t look) const noexcept;
    const std::vector<PatchLattice>& patches(std::size_t anchor) const noexcept {
      return placements_[anchor];
    }
    // The origin of a patch's frame in the scene (m).
    static curf::Vec3 patch_origin_m(const PatchLattice& patch) noexcept;

    // Every request's patches on stream: rows()[request * patches_per_anchor() + slot],
    // origins in the scene frame, vertices and films valid until the next compute.
    Status compute(const std::vector<SurfaceRequest>& requests, cudaStream_t stream) noexcept;
    const std::vector<SurfacePatchRow>& rows() const noexcept { return rows_; }

    // The JSON fields of the diagnostics record (without braces), anchors by look index.
    std::string diagnostics_json(const std::vector<std::int64_t>& anchors) const;

   private:
    static constexpr int kMomentCount = 6;
    // The surface's spectral moments of [k_lo, k_hi) on context's stream, waited for.
    Status band_moments(const ExecCtx& context,
                        double k_lo_rad_m,
                        double k_hi_rad_m,
                        std::array<double, kMomentCount>& out) noexcept;
    // The memory bounds and the leg offset of the planned patches.
    void plan_memory();
    // |U10| of the surface at the scene origin and the first transmission (host step on
    // stream).
    Status wind_speed(cudaStream_t stream, double& speed_mps) noexcept;
    // The sigma_h(E) table from the sub-grid bands' moments and the surface's wind (waited for).
    Status build_film_table(cudaStream_t stream) noexcept;
    Status sample(const PatchLattice& patch,
                  const std::vector<double>& times_s,
                  float* out,
                  cudaStream_t stream) noexcept;
    // A static patch's heights from its samples at t0 (waited for); invalid_argument when a
    // sample is not finite.
    Status static_heights(const PatchLattice& patch,
                          PatchHeights& heights,
                          cudaStream_t stream) noexcept;
    // A cluster's horizon reach H along (toward_x, toward_y) at horizontal
    // grazing grazing_rad over ground_m, from sample() calls of at most 2^20 points each
    // (waited for). area: where the swept occluder may reach, the bounding rectangle of
    // the finite samples when some sample is not finite (the search left the surface's
    // area), else unbounded.
    Status horizon(const MeshSpan& span,
                   double ground_m,
                   double grazing_rad,
                   double toward_x,
                   double toward_y,
                   double& horizon_m,
                   Rectangle& area,
                   cudaStream_t stream) noexcept;
    // The static plan of one anchor's clusters (heights per box, H per box).
    Status plan_static(const CollectionLooks& looks,
                       std::size_t first_look,
                       std::size_t end_look,
                       const std::vector<MeshSpan>& clusters,
                       std::vector<LatticeBox>& boxes,
                       std::vector<PatchHeights>& box_heights,
                       std::vector<double>& box_horizons_m,
                       cudaStream_t stream) noexcept;

    SurfacePatchSettings settings_{};
    IEnvironmentModel* surface_ = nullptr;
    ISurfaceReflectivity* reflectivity_ = nullptr;
    std::int32_t device_ = 0;
    Epoch epoch_{};
    double first_time_s_ = 0.0;
    double carrier_hz_ = 0.0;
    double update_s_ = 0.0;  // 0: a still resolved sea or a static surface, sampled once
    double k_top_rad_m_ = 0.0;
    double sigma_h_m_ = 0.0;
    double sigma_eta_m_ = 0.0;
    double slope_rms_ = 0.0;
    bool static_ = false;
    std::complex<double> permittivity_{1.0, 0.0};
    SurfaceSampleColumns columns_{};
    std::uint32_t fields_ = 0;
    std::uint32_t film_fields_ = 0;  // the wake's fields the surface provides
    bool wind_field_ = false;        // whether the surface provides its wind
    std::complex<double> foam_permittivity_{1.0, 0.0};
    double film_wind_mps_ = 0.0;
    std::int32_t film_table_nodes_ = 0;
    bool film_table_converged_ = true;
    std::vector<std::int64_t> anchors_;
    std::vector<std::vector<PatchLattice>> placements_;  // [anchor]
    std::vector<std::vector<PatchHeights>> heights_;     // [anchor], as placements_
    std::vector<std::vector<double>> horizons_m_;        // [anchor], as placements_ (static)
    std::uint32_t patches_per_anchor_ = 0;
    SurfaceLattice lattice_{0, 0, 0, 0, 0};
    std::size_t largest_patch_vertices_ = 0;
    std::size_t row_device_bytes_ = 0;
    std::size_t discovery_device_bytes_ = 0;
    std::size_t discovery_host_bytes_ = 0;
    std::size_t material_device_bytes_ = 0;
    std::size_t material_host_bytes_ = 0;
    std::size_t covered_bound_ = 0;  // min(box cells, the patches' cells)
    std::size_t material_count_ = 1;
    double patch_offset_m_ = 0.0;
    std::vector<SurfacePatchRow> rows_;
    internal::DeviceBuffer moments_, points_, time_index_, times_, samples_, vertices_, velocities_;
    internal::DeviceBuffer material_table_, cell_materials_;
    internal::DeviceBuffer films_, film_bands_, film_transition_, film_breaking_source_,
        film_table_, wind_query_;
  };

}  // namespace curf::complex_scene
