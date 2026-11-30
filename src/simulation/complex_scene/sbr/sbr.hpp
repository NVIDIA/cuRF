// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief N-bounce shooting and bouncing rays (SBR) with a physical-optics exit integral,
 *        on the GPU: face sequences discovered once at anchor geometries, then every
 *        candidate evaluated exactly at every pulse.
 *
 * Amplitudes follow the convention of
 * docs/explanation/simulation/physics/complex-scene-scattering.md: a PEC plate facing the radar is
 * +sqrt(4 pi) A / lambda, and the propagation phase exp(-jkL) is left to synthesis through the
 * equivalent point at L/2. The validated host evaluation that the GPU path is checked against is in
 * tests/complex_scene/reference/sbr_host_reference.hpp.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <curf/coordinates/math.hpp>
#include <curf/core/status.hpp>
#include <curf/core/types.hpp>
#include <memory>
#include <vector>

#include "mesh/geometry.hpp"
#include "mesh/materials.hpp"
#include "mesh/mesh.hpp"
#include "po/triangle_po.hpp"
#include "sbr/sequence_math.hpp"
#include "trace/tracer.hpp"

namespace curf::complex_scene {

  constexpr int kMaxRefinementLevels = 8;
  // Largest launch-grid node budget of one anchor; the smallest nonzero budget.
  constexpr std::size_t kMaxLaunchNodes = std::size_t{1} << 26;
  constexpr std::size_t kMinLaunchNodes = 64;

  using sbr_math::FaceSequence;

  // One radar geometry in the mesh frame: the transmitter, the receiver, the carrier
  // frequency, and the scene vertical (unit) from which the H/V axes are built.
  struct SbrGeometry {
    Vec3 tx_m;
    Vec3 rx_m;
    double frequency_hz;
    Vec3 up_direction = {0.0, 0.0, 1.0};
  };

  // Which launches propose face sequences at each anchor. Every runtime-vs-coverage
  // trade-off of discovery is here; evaluation is exact for every candidate.
  struct SbrDiscoveryControls {
    int max_bounces = 3;  // 2..kMaxBounces; order 1 is PO, not SBR
    // Node budget of the uniform launch grid per anchor and launch end, 0 (no grid) or
    // kMinLaunchNodes..kMaxLaunchNodes. The pitch is automatic: the finest that fits
    // the budget over the mesh's projected extent, never below lambda / 10.
    std::size_t launch_nodes = std::size_t{1} << 22;
    // Adaptive splitting of grid cells whose corner rays disagree on their face
    // sequence, 0..kMaxRefinementLevels; needs the grid.
    int refinement_levels = 0;
    // Rays per triangle facing the launch end: 0 (none), 1 (centroid) or 4 (centroid and
    // the barycentric points (0.5, 0.25, 0.25) and its two rotations).
    int facet_seed_rays = 1;
    // Also launch from the receiver and reverse what it finds (with a colocated
    // receiver: every found sequence reversed, without a second trace).
    bool from_receiver = true;
  };

  // What one discovery found: the candidates, and how many each kind of launch alone
  // proposed (transmitter grid, transmitter facet seeds, both, or only the receiver).
  struct SbrDiscoveryReport {
    std::size_t candidates = 0;
    std::size_t transmitter_grid_only = 0;
    std::size_t transmitter_seeds_only = 0;
    std::size_t transmitter_grid_and_seeds = 0;
    std::size_t receiver_only = 0;
    std::vector<double> anchor_seconds;  // wall time per anchor
  };

  struct SbrEvaluationControls {
    Polarization polarization = Polarization::hh;
    // Exit phase cells evaluated per device pass, which bounds the cell scratch.
    std::size_t cells_per_pass = std::size_t{1} << 18;
    // scene_sbr with a surface: refinement levels of partly blocked cells in every sequence
    // (see evaluate.hpp); 0 decides every cell's legs at its centroid. sbr and
    // scene_sbr without a surface keep 0.
    int blockage_levels = 0;
  };

  // One pulse row of an evaluation: the monostatic radar (mesh frame), its carrier, and
  // the scene vertical in the mesh frame at that row (unit), from which the H/V antenna
  // axes are built. A rotating mesh has a different vertical on each row.
  struct SbrRow {
    curf::Vec3 radar_m;
    double frequency_hz;
    curf::Vec3 up_direction;
  };

  // One mesh of a scene at one row, in the row's working frame (the scene frame minus
  // the row's origin): a mesh point x is at rotation * x + origin_m and moves at
  // velocity_m_s + angular_velocity x (point - body_origin_m), in rad/s and m/s.
  struct ScenePose {
    double rotation[3][3];
    curf::Vec3 origin_m;
    curf::Vec3 body_origin_m;
    curf::Vec3 velocity_m_s;
    curf::Vec3 angular_velocity;
  };

  // A scene row's working frame: its origin in the scene frame, the reach of the radar
  // legs next to the scene (m), and the point an unused path slot holds (frame).
  struct SceneRowExtent {
    curf::Vec3 origin_m;
    double leg_reach_m;
    curf::Vec3 unused_point_m;
  };

  // One surface patch at one row: a grid of the surface's label lattice whose vertex (0, 0) is
  // lattice point (i0, j0), with nx * ny cells (trace/surface_grid.hpp), its vertex positions
  // at the row's time in the patch's own frame and their velocities (m/s), placed at origin_m
  // in the row's working frame, and the wake's film at the vertices when the surface provides it.
  // nx = 0 marks an unused slot.
  struct SurfacePatchRow {
    const double* vertices_m;     // (nx + 1)(ny + 1) x, y, z
    const float* velocities_m_s;  // (nx + 1)(ny + 1) x, y, z
    // (nx + 1)(ny + 1) film modulus |E| (N/m), bubble void fraction and foam coverage (0 for a
    // field the surface lacks), or null without any of the three.
    const float* films;
    std::int32_t i0;
    std::int32_t j0;
    std::uint32_t nx;
    std::uint32_t ny;
    curf::Vec3 origin_m;
  };

  // The global ids of a scene's surface faces: triangle half of lattice cell (i, j) within the
  // run's lattice box [i0, i0 + nx) x [j0, j0 + ny) is first_face + 2 ((j - j0) nx + (i - i0))
  // + half. first_face is the scene's mesh triangle count; with no surface, nx = ny = 0.
  struct SurfaceLattice {
    std::int32_t first_face;
    std::int32_t i0;
    std::int32_t j0;
    std::uint32_t nx;
    std::uint32_t ny;
  };

  // One candidate of one row as a carrier: its equivalent point (m, in the row's frame: the
  // mesh frame, or a scene row's working frame) and its amplitude (sqrt(m^2), propagation
  // phase excluded). An unlit or blocked candidate holds the caller's unused point with
  // amplitude exactly 0.
  struct SbrPathCarrier {
    curf::Vec3 equivalent_m;
    c128 amplitude;
  };

  // Per row: how many candidates carry a path, and the shortest and longest total path
  // length among them (0 and 0 when none does).
  struct SbrRowSummary {
    std::uint64_t paths;
    double shortest_path_m;
    double longest_path_m;
  };

  // The full path of one (row, candidate), written by evaluate on request (device
  // memory). found is 0 when the candidate has no path at that row.
  struct SbrPathRecord {
    std::int32_t found;
    curf::Vec3 hit_points_m[kMaxBounces];
    double path_length_m;
    curf::Vec3 exit_m;
    curf::Vec3 equivalent_m;
    c128 amplitude;
  };

  // A candidate's path at one row on the host, as SbrSolver::paths returns it.
  struct SbrPath {
    int bounce_order;                                 // 2..max_bounces
    std::array<std::int64_t, kMaxBounces> triangles;  // face sequence, -1 padded
    std::array<Vec3, kMaxBounces> hit_points_m;       // through the largest visible cell
    double path_length_m;                             // radar -> hits -> radar, exact
    Vec3 exit_point_m;                                // last hit
    Vec3 equivalent_point_m;                          // radar + (L/2) * unit(exit - radar)
    std::complex<double> amplitude;
    std::size_t candidate;  // index in the candidate set
  };

  // invalid_argument for a material table PO refuses, or a mesh whose material ids,
  // vertex indices or vertices are malformed, or with more than 2^31 - 1 triangles.
  Status validate_sbr_mesh(const TriangleMesh& mesh, const std::vector<Material>& materials);

  // invalid_argument for discovery controls out of range, no launch kind selected, no
  // anchor, a non-positive frequency or a non-finite radar.
  Status validate_sbr_discovery(const std::vector<SbrGeometry>& anchors,
                                const SbrDiscoveryControls& controls);

  /**
   * SBR of one mesh on the current CUDA device. start uploads the mesh; discover traces
   * the anchors and fixes the candidate set; evaluate then computes every candidate at
   * any number of rows. The candidate set is sorted by bounce order, then face sequence,
   * and candidate k keeps index k until the next discover.
   *
   * Evaluation of one (row, candidate): the exit triangle is split into phase cells
   * (omitted curvature phase <= 0.1 rad); each cell is clipped to the sequence's ray tube
   * through the earlier faces, accepted when the path through its centroid is specular
   * and its N + 1 legs are unblocked (OptiX), and integrated with the Gordon form after
   * vector Fresnel transport. The path's exit point is the centroid of its largest
   * visible cell. Blockage covers this mesh only: the radar legs are traced over the last
   * 2 bounding-box diagonals next to the mesh.
   *
   * mesh, materials and tracer (built from mesh) must outlive the solver. Not
   * thread-safe.
   */
  class SbrSolver {
   public:
    SbrSolver();
    ~SbrSolver();
    SbrSolver(const SbrSolver&) = delete;
    SbrSolver& operator=(const SbrSolver&) = delete;

    // invalid_argument for a malformed mesh or material table, or a tracer built from
    // another mesh. diffuse: whether the solver scatters diffusely; only then does
    // a face's S reduce its specular reflection by sqrt(1 - S^2). Synchronous.
    Status start(const TriangleMesh& mesh,
                 const std::vector<Material>& materials,
                 bool diffuse,
                 Tracer& tracer);

    // Replaces the candidate set with every sequence of order 2..max_bounces the launches
    // find at the anchors. invalid_argument for controls out of range, no launch kind
    // selected, an empty anchor list, a non-positive frequency or a radar inside the
    // mesh's bounding sphere; work_limit when refinement exceeds 2^26 rays, or as soon as
    // the set exceeds max_candidates (0 = unbounded). Synchronous.
    Status discover(const std::vector<SbrGeometry>& anchors,
                    const SbrDiscoveryControls& controls,
                    SbrDiscoveryReport& report,
                    std::size_t max_candidates = 0);

    // Upper bound of the transient device bytes discover holds with these controls and
    // max_candidates (> 0), beyond the solver's own arrays, for planning: one pass of
    // samples and sequences, the staged prefixes and the merge of the sorted set, and
    // with refinement the grid's sequences and cells.
    static std::size_t discovery_bytes(const SbrDiscoveryControls& controls,
                                       std::size_t max_candidates) noexcept;

    // Replaces the candidate set with the given sequences, sorted and de-duplicated, in
    // place of discover when the face sequences to evaluate are known. invalid_argument
    // for a sequence of order below 2 or a face outside the mesh.
    Status use_candidates(std::vector<FaceSequence> sequences);

    std::size_t candidate_count() const noexcept;
    // Host copy of the candidate set, in index order.
    Status candidates(std::vector<FaceSequence>& sequences) const;

    // Device bytes evaluate holds for up to row_capacity rows of candidate_capacity
    // candidates of order <= max_bounces (scratch per (row, candidate) and per cell
    // pass), for planning.
    static std::size_t evaluation_bytes(std::size_t row_capacity,
                                        std::size_t candidate_capacity,
                                        int max_bounces,
                                        const SbrEvaluationControls& controls) noexcept;

    // Every candidate at rows[0 .. row_count) (device memory), queued on stream:
    // slots[row * slot_stride + k] receives candidate k at that row (device memory,
    // slot_stride >= candidate_count(); other slots are not written); summaries[row]
    // (host memory) the row's path count and length range. With records non-null (device
    // memory, same layout as slots), each entry's path is also written in full for
    // diagnostics. Each row's up_direction is its scene vertical (mesh frame); the
    // caller passes unit vectors. Waits for the work before returning. invalid_argument when a
    // visible path's transmit or receive direction is parallel to its row's up_direction (|u x d|
    // <= 1e-12); work_limit (reported first) when an exit triangle needs more than 4^8
    // phase cells; internal when a path evaluates to a non-finite amplitude or position.
    // Rows are not validated: the caller passes finite radars and positive frequencies.
    Status evaluate(const SbrRow* rows,
                    int row_count,
                    const SbrEvaluationControls& controls,
                    const curf::Vec3& unused_point_m,
                    SbrPathCarrier* slots,
                    std::size_t slot_stride,
                    SbrRowSummary* summaries,
                    cudaStream_t stream,
                    SbrPathRecord* records = nullptr);

    // Host form of evaluate with full path records, to inspect paths: evaluate at each
    // geometry (monostatic, tx_m == rx_m; carrier frequency_hz) and return the candidates
    // with a path, per geometry, in candidate order. Each geometry keeps its own
    // up_direction. Synchronous.
    Status paths(const std::vector<SbrGeometry>& geometries,
                 const SbrEvaluationControls& controls,
                 std::vector<std::vector<SbrPath>>& paths);

   private:
    struct State;
    std::unique_ptr<State> state_;
  };

  // One-call SBR at one geometry on the host: discover there, then evaluate there
  // (SbrSolver::paths). Synchronous.
  Status sbr_paths(const TriangleMesh& mesh,
                   const std::vector<Material>& materials,
                   bool diffuse,
                   const SbrGeometry& geometry,
                   const SbrDiscoveryControls& discovery,
                   const SbrEvaluationControls& evaluation,
                   Tracer& tracer,
                   std::vector<SbrPath>& paths);

}  // namespace curf::complex_scene
