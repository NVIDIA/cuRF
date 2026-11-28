// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Device evaluation of a fixed candidate set at a block of rows: per (row,
 *        candidate) the exit phase cells, per cell the clipped exit-face PO and its leg
 *        occlusion, then per (row, candidate) the path carrier. The faces come from a row
 *        frame: one mesh in its own frame (sbr), or every mesh of a scene posed per row.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <curf_internal/device_buffer.hpp>
#include <vector>

#include "mesh/materials.hpp"
#include "mesh/mesh.hpp"
#include "po/triangle_po_math.hpp"
#include "sbr/sbr.hpp"
#include "sbr/sequence_math.hpp"
#include "surface/sea_film.hpp"
#include "trace/ray_queries.hpp"
#include "trace/surface_grid.hpp"

namespace curf::complex_scene::sbr_detail {

  // The device scratch of evaluate_candidates, grown on demand and kept between calls.
  struct EvaluationScratch {
    // std::uint64_t per (row, candidate): its phase cells. Once they are summed, the cell
    // lists of the passes listed together when it holds at least one pass, else
    // cell_entries and cell_indices hold one pass's (evaluate.cu).
    internal::DeviceBuffer entry_cells;
    internal::DeviceBuffer entry_ends;       // std::uint64_t: inclusive sum of entry_cells
    internal::DeviceBuffer entry_levels;     // std::int32_t: phase-cell level
    internal::DeviceBuffer entry_reference;  // double: reference path length (m)
    internal::DeviceBuffer accumulators;     // per (row, candidate) sums over its visible cells
    internal::DeviceBuffer scan_temporary;
    internal::DeviceBuffer active_entries;    // std::uint32_t: the entries with cells, in order
    internal::DeviceBuffer active_count;      // std::int32_t: how many there are
    internal::DeviceBuffer select_temporary;  // the compaction's scratch
    internal::DeviceBuffer cells;             // per cell of one pass
    internal::DeviceBuffer rays;              // rays_per_cell(.., 0) leg rays per cell of one pass
    internal::DeviceBuffer ray_frames;        // posed frames only: std::uint32_t row per leg ray
    internal::DeviceBuffer blocked;           // one byte per leg ray
    internal::DeviceBuffer summed;        // one bit per cell of one pass: lit with every leg clear
    internal::DeviceBuffer cell_entries;  // std::uint32_t per cell of one pass: its entry
    internal::DeviceBuffer
        cell_indices;  // std::uint32_t per cell of one pass: its phase-cell index
    internal::DeviceBuffer counters;
    internal::DeviceBuffer states;       // std::uint8_t per cell of one pass: CellState
    internal::DeviceBuffer mixed_count;  // std::int32_t: the length of the last mixed list
    internal::DeviceBuffer pass_mixed;   // std::uint32_t per cell of one pass: its mixed cells
    // Per blockage level 1..: one group of kRefinedCellsPerLevel children of the previous
    // level's mixed cells, and the mixed ones among them.
    struct Level {
      internal::DeviceBuffer cells;    // CellOutput
      internal::DeviceBuffer entries;  // std::uint32_t
      internal::DeviceBuffer
          indices;  // std::uint32_t: phase-cell index at the entry's level + depth
      internal::DeviceBuffer states;  // std::uint8_t
      internal::DeviceBuffer mixed;   // std::uint32_t: the mixed children, in order
    };
    std::vector<Level> levels;
  };

  // Children per blockage level held at once: a level's mixed cells are refined in groups
  // of a quarter of this, each group's subtree to the end before the next group, so the
  // refinement scratch is fixed and no number of partly blocked cells overflows it.
  inline constexpr std::size_t kRefinedCellsPerLevel = std::size_t{1} << 18;

  // Every row in one mesh's own frame (sbr): the rows' radars are in the mesh frame, the
  // legs keep their last leg_reach_m next to the mesh, and an unused slot holds
  // unused_point_m. Leg rays are traced against the mesh's own tracer.
  struct MeshRowFrame {
    static constexpr bool kPosed = false;

    sbr_math::MeshFaces faces_m;
    double leg_reach_m;
    curf::Vec3 unused_point_m;

    CURF_SBR_HD const sbr_math::MeshFaces& faces(std::size_t) const { return faces_m; }
    // Meshes carry no foam.
    CURF_SBR_HD bool foam() const { return false; }
    CURF_SBR_HD const PoSurface& surface(const PoSurface* surfaces, std::int32_t face) const {
      return surfaces[face];
    }
    CURF_SBR_HD PoSurface surface(const PoSurface* surfaces,
                                  std::int32_t face,
                                  std::size_t,
                                  FaceFoam&) const {
      return surfaces[face];
    }
    CURF_SBR_HD double leg_reach(std::size_t) const { return leg_reach_m; }
    CURF_SBR_HD curf::Vec3 unused_point(std::size_t) const { return unused_point_m; }
    CURF_SBR_HD bool is_surface(std::int32_t) const { return false; }
  };

  // The faces of a scene at one row: mesh-frame vertices posed by their mesh's pose, and
  // the surface faces of the row's surface patches (a surface face outside every patch is
  // degenerate, so no path uses it).
  struct PosedFaces {
    const double* vertices_m;                // mesh frames, every mesh (global vertex indices)
    const std::uint32_t* indices;            // three global vertex indices per global face
    const std::uint32_t* face_meshes;        // per global face below the surface's, its mesh
    const ScenePose* poses;                  // this row's pose of each mesh
    const SurfacePatchRow* surface_patches;  // this row's patches
    std::uint32_t surface_patch_count;
    SurfaceLattice lattice;

    CURF_SBR_HD bool is_surface(std::int32_t face) const {
      return lattice.nx != 0 && face >= lattice.first_face;
    }

    CURF_SBR_HD const ScenePose& pose_of(std::int32_t face) const {
      return poses[face_meshes[face]];
    }

    // The patch holding surface face `face` and the face's vertex indices in it; false when
    // no patch of the row holds it.
    CURF_SBR_HD bool surface_corners(std::int32_t face,
                                     const SurfacePatchRow*& patch,
                                     unsigned long long (&corners)[3]) const {
      const auto local = static_cast<std::uint32_t>(face - lattice.first_face);
      const std::uint32_t cell = local / 2;
      const std::int32_t i = lattice.i0 + static_cast<std::int32_t>(cell % lattice.nx);
      const std::int32_t j = lattice.j0 + static_cast<std::int32_t>(cell / lattice.nx);
      for (std::uint32_t slot = 0; slot < surface_patch_count; ++slot) {
        const SurfacePatchRow& candidate = surface_patches[slot];
        const std::int32_t di = i - candidate.i0;
        const std::int32_t dj = j - candidate.j0;
        if (di < 0 || dj < 0 || di >= std::int32_t(candidate.nx) ||
            dj >= std::int32_t(candidate.ny))
          continue;
        patch = &candidate;
        grid_triangle_vertices(
            2ull * (std::uint64_t(dj) * candidate.nx + std::uint64_t(di)) + local % 2,
            candidate.nx,
            corners);
        return true;
      }
      return false;
    }

    // rotation * x + origin, each component summing x, y, z in order, then the origin; a
    // surface face's patch vertices plus the patch origin.
    CURF_SBR_HD void triangle(std::int32_t face, sbr_math::V3 (&corners_m)[3]) const {
      if (is_surface(face)) {
        const SurfacePatchRow* patch = nullptr;
        unsigned long long corners[3];
        if (!surface_corners(face, patch, corners)) {
          for (sbr_math::V3& corner_m : corners_m) corner_m = {0.0, 0.0, 0.0};
          return;
        }
        for (int corner = 0; corner < 3; ++corner) {
          const double* local_m = patch->vertices_m + 3 * corners[corner];
          corners_m[corner] = {local_m[0] + patch->origin_m.x,
                               local_m[1] + patch->origin_m.y,
                               local_m[2] + patch->origin_m.z};
        }
        return;
      }
      const ScenePose& pose = pose_of(face);
      const std::uint32_t* corners = indices + 3 * std::size_t(face);
      for (int corner = 0; corner < 3; ++corner) {
        const double* local_m = vertices_m + 3 * std::size_t(corners[corner]);
        double posed_m[3];
        for (int j = 0; j < 3; ++j)
          posed_m[j] = pose.rotation[j][0] * local_m[0] + pose.rotation[j][1] * local_m[1] +
                       pose.rotation[j][2] * local_m[2];
        corners_m[corner] = {posed_m[0] + pose.origin_m.x,
                             posed_m[1] + pose.origin_m.y,
                             posed_m[2] + pose.origin_m.z};
      }
    }

    // The scene velocity of the material point of face `face` at frame point point_m: its
    // mesh's v + w x lever, or the surface vertices' velocities interpolated barycentrically.
    CURF_SBR_HD sbr_math::V3 velocity(std::int32_t face, sbr_math::V3 point_m) const {
      if (is_surface(face)) {
        const SurfacePatchRow* patch = nullptr;
        unsigned long long corners[3];
        if (!surface_corners(face, patch, corners)) return {0.0, 0.0, 0.0};
        sbr_math::V3 vertex_m[3];
        sbr_math::V3 vertex_velocity[3];
        for (int corner = 0; corner < 3; ++corner) {
          const double* local_m = patch->vertices_m + 3 * corners[corner];
          const float* local_velocity = patch->velocities_m_s + 3 * corners[corner];
          vertex_m[corner] = {local_m[0] + patch->origin_m.x,
                              local_m[1] + patch->origin_m.y,
                              local_m[2] + patch->origin_m.z};
          vertex_velocity[corner] = {local_velocity[0], local_velocity[1], local_velocity[2]};
        }
        const sbr_math::V3 normal = curf::cross(curf::subtract(vertex_m[1], vertex_m[0]),
                                                curf::subtract(vertex_m[2], vertex_m[0]));
        const double doubled_area = curf::dot(normal, normal);
        if (!(doubled_area > 0.0)) return vertex_velocity[0];
        sbr_math::V3 velocity_m_s{0.0, 0.0, 0.0};
        for (int corner = 0; corner < 3; ++corner) {
          const sbr_math::V3 edge_m =
              curf::subtract(vertex_m[(corner + 2) % 3], vertex_m[(corner + 1) % 3]);
          const double weight =
              curf::dot(curf::cross(edge_m, curf::subtract(point_m, vertex_m[(corner + 1) % 3])),
                        normal) /
              doubled_area;
          velocity_m_s =
              sbr_math::add(velocity_m_s, sbr_math::scale(vertex_velocity[corner], weight));
        }
        return velocity_m_s;
      }
      const ScenePose& pose = pose_of(face);
      const sbr_math::V3 lever_m = curf::subtract(point_m, pose.body_origin_m);
      return sbr_math::add(pose.velocity_m_s, curf::cross(pose.angular_velocity, lever_m));
    }
  };

  // Every mesh of a scene posed per row (scene_sbr), each row in its own working frame:
  // the rows' radars are in that frame, leg rays are traced in the row's frame of the
  // scene tracer, and evaluation also writes each path's velocity. With a surface,
  // every row has up to surface_patches_per_row patches; a surface face's material is its
  // lattice cell's table entry, or surface_default without a per-cell index, changed per face
  // by the wake's film where the row's patch carries it (sea_face_surface with surface_film,
  // the mean of the face's three vertex films); a candidate with a surface face before its
  // exit face is evaluated in its reciprocal order when that order has fewer
  // (evaluated_sequence in evaluate.cu).
  struct PosedRowFrame {
    static constexpr bool kPosed = true;

    const double* vertices_m;
    const std::uint32_t* indices;
    const std::uint32_t* face_meshes;
    const ScenePose* poses;  // [row][mesh]
    std::uint32_t mesh_count;
    const SceneRowExtent* extents;           // [row]
    const SurfacePatchRow* surface_patches;  // [row][slot]
    std::uint32_t surface_patches_per_row;
    SurfaceLattice lattice;
    PoSurface surface_default;  // the material of every surface face without an index
    // Device, or null: the material table, and per lattice cell (i - i0) + (j - j0) nx of
    // the lattice box its entry.
    const PoSurface* surface_materials;
    const std::uint32_t* cell_materials;
    SeaFilmView surface_film{};  // elasticity_count 0: the surface has none of the wake's fields

    CURF_SBR_HD PosedFaces faces(std::size_t row) const {
      return {vertices_m,
              indices,
              face_meshes,
              poses + row * mesh_count,
              surface_patches + row * surface_patches_per_row,
              surface_patches_per_row,
              lattice};
    }
    CURF_SBR_HD bool is_surface(std::int32_t face) const {
      return lattice.nx != 0 && face >= lattice.first_face;
    }
    // Whether surface faces may carry foam: the surface provides the wake's fields.
    CURF_SBR_HD bool foam() const { return surface_film.elasticity_count != 0; }
    // A mesh face's material, or a surface face's: local = face - first_face, cell
    // local / 2 (both triangles of a cell share it).
    CURF_SBR_HD const PoSurface& surface(const PoSurface* surfaces, std::int32_t face) const {
      if (!is_surface(face)) return surfaces[face];
      if (cell_materials == nullptr) return surface_default;
      const auto local = static_cast<std::uint32_t>(face - lattice.first_face);
      return surface_materials[cell_materials[local / 2]];
    }
    // The face's material changed by the wake's film where the row's patch carries it, and its
    // foam into `foam` (unchanged for a face without one).
    CURF_SBR_HD PoSurface surface(const PoSurface* surfaces,
                                  std::int32_t face,
                                  std::size_t row,
                                  FaceFoam& foam) const {
      const PoSurface& material = surface(surfaces, face);
      if (!is_surface(face) || surface_film.elasticity_count == 0) return material;
      const SurfacePatchRow* patch = nullptr;
      unsigned long long corners[3];
      if (!faces(row).surface_corners(face, patch, corners) || patch->films == nullptr)
        return material;
      // The mean of the three vertices' clamped samples.
      SeaFaceFilm film{};
      for (int corner = 0; corner < 3; ++corner) {
        const float* sample = patch->films + 3 * corners[corner];
        const SeaFaceFilm vertex = clamped_film({sample[0], sample[1], sample[2]});
        film.elasticity_n_m += vertex.elasticity_n_m;
        film.bubble_fraction += vertex.bubble_fraction;
        film.foam_coverage += vertex.foam_coverage;
      }
      film = {film.elasticity_n_m / 3.0, film.bubble_fraction / 3.0, film.foam_coverage / 3.0};
      foam = sea_face_foam(surface_film, film);
      return sea_face_surface(material, surface_film, film);
    }
    CURF_SBR_HD double leg_reach(std::size_t row) const { return extents[row].leg_reach_m; }
    CURF_SBR_HD curf::Vec3 unused_point(std::size_t row) const {
      return extents[row].unused_point_m;
    }
  };

  struct EvaluationInputs {
    const PoSurface* surfaces;                 // device, one per triangle
    const sbr_math::FaceSequence* candidates;  // device
    std::size_t candidate_count;
    int legs_per_cell;   // largest candidate order + 1
    const SbrRow* rows;  // device
    int row_count;
    Polarization polarization;
    sbr_math::Tolerances tolerances;
    double leg_offset_m;  // lift of each hit off its face for the leg rays
    // Up to this many levels of children for a lit cell whose legs at its probe points
    // (sbr_math::kBlockageProbes) disagree with its centroid's, in every sequence; 0 decides
    // every cell at its centroid.
    int blockage_levels;
    std::size_t cells_per_pass;
    SbrPathCarrier* slots;    // device, row r candidate k at r * slot_stride + k
    std::size_t slot_stride;  // >= candidate_count
    // Device, one per candidate, or null: candidate k's slot is candidate_slots[k] instead of
    // k, and every slot of the rows starts unused (zero amplitude at the row's unused point,
    // zero velocity), so slots no candidate takes stay so.
    const std::uint32_t* candidate_slots;
    // Row r's leg rays are traced in the tracer's frame frame_offset + r.
    std::uint32_t frame_offset;
    SbrRowSummary* summaries;  // host [row_count]
    SbrPathRecord* records;    // device, the layout of slots, or null
    curf::Vec3* velocities;    // posed frames: device, the layout of slots; else null
  };

  // The geometry tolerances of a scene whose largest mesh has this bounding-box diagonal.
  sbr_math::Tolerances sbr_tolerances(double diagonal_m);

  // Appends the PO surface of each of mesh's triangles, from its material.
  void append_face_surfaces(const TriangleMesh& mesh,
                            const std::vector<Material>& materials,
                            bool diffuse,
                            std::vector<PoSurface>& surfaces);

  // Leg rays per cell at `depth` levels below its entry's level: the centroid's legs, and
  // each probe's while the cell can still be refined (depth below blockage_levels).
  CURF_SBR_HD inline int rays_per_cell(int legs_per_cell, int blockage_levels, int depth) noexcept {
    return legs_per_cell * (depth < blockage_levels ? 1 + sbr_math::kBlockageProbes : 1);
  }

  // Device bytes of the scratch for entries (row, candidate) pairs and one cell pass of
  // cells_per_pass cells with rays_per_cell(legs_per_cell, blockage_levels, 0) leg rays each
  // (and their ray frames when posed), and with blockage_levels the fixed refinement
  // scratch: kRefinedCellsPerLevel children per level.
  std::size_t evaluation_scratch_bytes(std::size_t entries,
                                       std::size_t cells_per_pass,
                                       int legs_per_cell,
                                       int blockage_levels,
                                       bool posed) noexcept;

  // Queues the evaluation on stream and waits for it: two host synchronizations, one for
  // the cell total and one for the summaries and error flags, and with blockage_levels one
  // per pass of cells and one per group of mixed cells refined at each level. Frame is
  // MeshRowFrame or PosedRowFrame; posed frames tag every leg ray with its row for `queries`,
  // and write inputs.velocities: v = (dL/dt / 2) unit(exit - radar), dL/dt summed over the
  // bounce points' velocities with the radar held fixed. An unlit candidate gets velocity 0.
  template <class Frame>
  Status evaluate_candidates(const EvaluationInputs& inputs,
                             const Frame& frame,
                             RayQueries& queries,
                             EvaluationScratch& scratch,
                             cudaStream_t stream);

}  // namespace curf::complex_scene::sbr_detail
