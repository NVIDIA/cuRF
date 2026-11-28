// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief SbrSolver: validation, the device mesh and surfaces, discovery at anchors
 *        (discovery.cu) and evaluation of the candidate set (evaluate.cu).
 */
#include "sbr/sbr.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "po/triangle_po_math.hpp"
#include "sbr/discovery.hpp"
#include "sbr/evaluate.hpp"
#include "sbr/launch.hpp"

namespace curf::complex_scene {
  namespace {

    // An up_direction is accepted when its length is 1 within this tolerance.
    constexpr double kUpDirectionLengthTolerance = 1.0e-9;
    // Geometry tolerances, as fractions of the mesh's bounding-box diagonal: polygon
    // clipping, the hit-inside-triangle test of an accepted path, and the smallest lit
    // polygon kept (as a fraction of the diagonal squared).
    constexpr double kClipToleranceFraction = 1.0e-10;
    constexpr double kPathToleranceFraction = 1.0e-8;
    constexpr double kMinimumAreaFraction = 1.0e-12;

    bool is_finite(const Vec3& value) {
      return std::isfinite(value[0]) && std::isfinite(value[1]) && std::isfinite(value[2]);
    }

    bool is_unit(const Vec3& value) {
      return is_finite(value) && std::abs(norm(value) - 1.0) <= kUpDirectionLengthTolerance;
    }

    curf::Vec3 sdk_vector(const Vec3& value) { return {value[0], value[1], value[2]}; }

    Vec3 host_vector(const curf::Vec3& value) { return {value.x, value.y, value.z}; }

  }  // namespace

  namespace sbr_detail {

    sbr_math::Tolerances sbr_tolerances(double diagonal_m) {
      return {kClipToleranceFraction * diagonal_m,
              kPathToleranceFraction * diagonal_m,
              kMinimumAreaFraction * diagonal_m * diagonal_m};
    }

    void append_face_surfaces(const TriangleMesh& mesh,
                              const std::vector<Material>& materials,
                              bool diffuse,
                              std::vector<PoSurface>& surfaces) {
      for (std::size_t triangle = 0; triangle < mesh.triangles.size(); ++triangle)
        surfaces.push_back(po_detail::po_surface(materials[mesh.material_ids[triangle]], diffuse));
    }

  }  // namespace sbr_detail

  Status validate_sbr_mesh(const TriangleMesh& mesh, const std::vector<Material>& materials) {
    for (const Material& material : materials) {
      const Status status = validate_po_material(material);
      if (!is_ok(status)) return status;
    }
    if (mesh.material_ids.size() != mesh.triangles.size())
      return failure(StatusCode::invalid_argument,
                     "SBR: mesh material_ids must have one entry per triangle");
    if (mesh.triangles.size() > std::size_t(std::numeric_limits<std::int32_t>::max()))
      return failure(StatusCode::invalid_argument,
                     "SBR: the mesh has more than 2^31 - 1 triangles");
    for (const Vec3& vertex_m : mesh.vertices_m)
      if (!is_finite(vertex_m))
        return failure(StatusCode::invalid_argument, "SBR: mesh vertices must be finite");
    for (std::size_t triangle = 0; triangle < mesh.triangles.size(); ++triangle) {
      if (mesh.material_ids[triangle] >= materials.size())
        return failure(StatusCode::invalid_argument, "SBR: mesh material id has no material");
      for (const std::uint32_t vertex : mesh.triangles[triangle])
        if (vertex >= mesh.vertices_m.size())
          return failure(StatusCode::invalid_argument, "SBR: mesh vertex index out of range");
    }
    return success();
  }

  Status validate_sbr_discovery(const std::vector<SbrGeometry>& anchors,
                                const SbrDiscoveryControls& controls) {
    if (controls.max_bounces < 2 || controls.max_bounces > kMaxBounces)
      return failure(StatusCode::invalid_argument, "SBR: max_bounces must be in 2..8");
    if (controls.launch_nodes != 0 &&
        (controls.launch_nodes < kMinLaunchNodes || controls.launch_nodes > kMaxLaunchNodes))
      return failure(StatusCode::invalid_argument, "SBR: launch_nodes must be 0 or in 64..2^26");
    if (controls.refinement_levels < 0 || controls.refinement_levels > kMaxRefinementLevels)
      return failure(StatusCode::invalid_argument, "SBR: refinement_levels must be in 0..8");
    if (controls.refinement_levels > 0 && controls.launch_nodes == 0)
      return failure(StatusCode::invalid_argument, "SBR: refinement_levels needs the launch grid");
    if (controls.facet_seed_rays != 0 && controls.facet_seed_rays != 1 &&
        controls.facet_seed_rays != 4)
      return failure(StatusCode::invalid_argument, "SBR: facet_seed_rays must be 0, 1 or 4");
    if (controls.launch_nodes == 0 && controls.facet_seed_rays == 0)
      return failure(StatusCode::invalid_argument,
                     "SBR: discovery needs the launch grid or facet seeds");
    if (anchors.empty())
      return failure(StatusCode::invalid_argument, "SBR: discovery needs at least one anchor");
    for (const SbrGeometry& anchor : anchors) {
      if (!(anchor.frequency_hz > 0.0) || !std::isfinite(anchor.frequency_hz))
        return failure(StatusCode::invalid_argument, "SBR: frequency_hz must be positive");
      if (!is_finite(anchor.tx_m) || !is_finite(anchor.rx_m))
        return failure(StatusCode::invalid_argument, "SBR: radar positions must be finite");
    }
    return success();
  }

  struct SbrSolver::State {
    const TriangleMesh* mesh = nullptr;
    Tracer* tracer = nullptr;
    cudaStream_t stream = nullptr;
    sbr_detail::SbrTraceSession session;
    internal::DeviceBuffer surfaces;  // PoSurface per triangle
    sbr_detail::DeviceCandidates candidates;
    int legs_per_cell = 3;
    double offset_m = 0.0;
    double diagonal_m = 0.0;
    sbr_detail::EvaluationScratch scratch;

    ~State() {
      if (stream != nullptr) {
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
      }
    }
  };

  SbrSolver::SbrSolver() : state_(std::make_unique<State>()) {}

  SbrSolver::~SbrSolver() = default;

  Status SbrSolver::start(const TriangleMesh& mesh,
                          const std::vector<Material>& materials,
                          bool diffuse,
                          Tracer& tracer) {
    state_ = std::make_unique<State>();
    Status status = validate_sbr_mesh(mesh, materials);
    if (is_ok(status) && tracer.triangle_count() != mesh.triangles.size())
      status =
          failure(StatusCode::invalid_argument, "SBR: the tracer must be built from the same mesh");
    if (!is_ok(status)) return status;
    status = cuda_status(cudaStreamCreateWithFlags(&state_->stream, cudaStreamNonBlocking));
    if (!is_ok(status)) return status;
    if (!mesh.triangles.empty()) {
      state_->offset_m = shadow_ray_offset_m(mesh);
      state_->diagonal_m = mesh_bounds(mesh).diagonal_m();
      status = state_->session.start(mesh, tracer, state_->offset_m, state_->stream);
      if (!is_ok(status)) return status;
      std::vector<PoSurface> surfaces;
      sbr_detail::append_face_surfaces(mesh, materials, diffuse, surfaces);
      status = state_->surfaces.reserve(surfaces.size() * sizeof(PoSurface));
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(state_->surfaces.data(),
                                             surfaces.data(),
                                             surfaces.size() * sizeof(PoSurface),
                                             cudaMemcpyHostToDevice,
                                             state_->stream));
      // evaluate reads the uploads on the caller's stream.
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(state_->stream));
      if (!is_ok(status)) return status;
    }
    // Set last: discover and evaluate treat a solver without a mesh as not started.
    state_->mesh = &mesh;
    state_->tracer = &tracer;
    return success();
  }

  std::size_t SbrSolver::discovery_bytes(const SbrDiscoveryControls& controls,
                                         std::size_t max_candidates) noexcept {
    return sbr_detail::discovery_transient_bytes(controls, max_candidates);
  }

  Status SbrSolver::discover(const std::vector<SbrGeometry>& anchors,
                             const SbrDiscoveryControls& controls,
                             SbrDiscoveryReport& report,
                             std::size_t max_candidates) {
    report = SbrDiscoveryReport{};
    state_->candidates.count = 0;
    if (state_->mesh == nullptr)
      return failure(StatusCode::invalid_argument, "SBR: the solver was not started");
    Status status = validate_sbr_discovery(anchors, controls);
    if (!is_ok(status) || state_->mesh->triangles.empty()) return status;
    status = sbr_detail::discover_candidates(*state_->mesh,
                                             state_->session,
                                             anchors,
                                             controls,
                                             max_candidates,
                                             state_->stream,
                                             state_->candidates,
                                             report);
    if (!is_ok(status) || state_->candidates.count == 0) return status;
    // The set is sorted by order, so the last candidate has the largest.
    FaceSequence last{};
    status = cuda_status(
        cudaMemcpy(&last,
                   static_cast<const FaceSequence*>(state_->candidates.sequences.data()) +
                       (state_->candidates.count - 1),
                   sizeof(last),
                   cudaMemcpyDeviceToHost));
    state_->legs_per_cell = sbr_math::sequence_order(last) + 1;
    return status;
  }

  Status SbrSolver::use_candidates(std::vector<FaceSequence> sequences) {
    state_->candidates.count = 0;
    if (state_->mesh == nullptr)
      return failure(StatusCode::invalid_argument, "SBR: the solver was not started");
    for (const FaceSequence& sequence : sequences) {
      const int order = sbr_math::sequence_order(sequence);
      if (order < 2)
        return failure(StatusCode::invalid_argument, "SBR: a candidate has order below 2");
      for (int face = 0; face < kMaxBounces; ++face) {
        const std::int32_t triangle = sequence.faces[face];
        if ((face < order && std::size_t(triangle) >= state_->mesh->triangles.size()) ||
            (face >= order && triangle != -1))
          return failure(StatusCode::invalid_argument, "SBR: a candidate face is out of range");
      }
    }
    std::sort(sequences.begin(), sequences.end(), sbr_math::SequenceLess{});
    sequences.erase(std::unique(sequences.begin(), sequences.end(), sbr_math::SequenceEqual{}),
                    sequences.end());
    if (sequences.empty()) return success();
    Status status = state_->candidates.sequences.reserve(sequences.size() * sizeof(FaceSequence));
    if (is_ok(status)) status = state_->candidates.sources.reserve(sequences.size());
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(state_->candidates.sequences.data(),
                                           sequences.data(),
                                           sequences.size() * sizeof(FaceSequence),
                                           cudaMemcpyHostToDevice,
                                           state_->stream));
    if (is_ok(status))
      status = cuda_status(
          cudaMemsetAsync(state_->candidates.sources.data(), 0, sequences.size(), state_->stream));
    // evaluate reads the candidates on the caller's stream.
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(state_->stream));
    if (!is_ok(status)) return status;
    state_->candidates.count = sequences.size();
    state_->legs_per_cell = sbr_math::sequence_order(sequences.back()) + 1;
    return success();
  }

  std::size_t SbrSolver::candidate_count() const noexcept { return state_->candidates.count; }

  Status SbrSolver::candidates(std::vector<FaceSequence>& sequences) const {
    sequences.resize(state_->candidates.count);
    if (sequences.empty()) return success();
    return cuda_status(cudaMemcpy(sequences.data(),
                                  state_->candidates.sequences.data(),
                                  sequences.size() * sizeof(FaceSequence),
                                  cudaMemcpyDeviceToHost));
  }

  std::size_t SbrSolver::evaluation_bytes(std::size_t row_capacity,
                                          std::size_t candidate_capacity,
                                          int max_bounces,
                                          const SbrEvaluationControls& controls) noexcept {
    return sbr_detail::evaluation_scratch_bytes(row_capacity * candidate_capacity,
                                                controls.cells_per_pass,
                                                max_bounces + 1,
                                                0,
                                                false);
  }

  Status SbrSolver::evaluate(const SbrRow* rows,
                             int row_count,
                             const SbrEvaluationControls& controls,
                             const curf::Vec3& unused_point_m,
                             SbrPathCarrier* slots,
                             std::size_t slot_stride,
                             SbrRowSummary* summaries,
                             cudaStream_t stream,
                             SbrPathRecord* records) {
    if (state_->mesh == nullptr)
      return failure(StatusCode::invalid_argument, "SBR: the solver was not started");
    if (row_count < 0) return failure(StatusCode::invalid_argument, "SBR: row_count must be >= 0");
    if (controls.polarization != Polarization::hh && controls.polarization != Polarization::vv)
      return failure(StatusCode::invalid_argument, "SBR: polarization must be hh or vv");
    if (controls.cells_per_pass == 0)
      return failure(StatusCode::invalid_argument, "SBR: cells_per_pass must be positive");
    if (slot_stride < state_->candidates.count)
      return failure(StatusCode::invalid_argument, "SBR: slot_stride is below the candidate count");
    for (int row = 0; row < row_count; ++row) summaries[row] = {0, 0.0, 0.0};
    if (row_count == 0 || state_->candidates.count == 0) return success();

    const double diagonal_m = state_->diagonal_m;
    sbr_detail::EvaluationInputs inputs{};
    inputs.surfaces = static_cast<const PoSurface*>(state_->surfaces.data());
    inputs.candidates = static_cast<const FaceSequence*>(state_->candidates.sequences.data());
    inputs.candidate_count = state_->candidates.count;
    inputs.legs_per_cell = state_->legs_per_cell;
    inputs.rows = rows;
    inputs.row_count = row_count;
    inputs.polarization = controls.polarization;
    inputs.tolerances = sbr_detail::sbr_tolerances(diagonal_m);
    inputs.leg_offset_m = state_->offset_m;
    inputs.cells_per_pass = controls.cells_per_pass;
    inputs.slots = slots;
    inputs.slot_stride = slot_stride;
    inputs.summaries = summaries;
    inputs.records = records;
    inputs.velocities = nullptr;
    const sbr_detail::MeshRowFrame frame{{state_->session.vertices_m(), state_->session.indices()},
                                         2.0 * diagonal_m + state_->offset_m,
                                         unused_point_m};
    return sbr_detail::evaluate_candidates(inputs, frame, *state_->tracer, state_->scratch, stream);
  }

  Status SbrSolver::paths(const std::vector<SbrGeometry>& geometries,
                          const SbrEvaluationControls& controls,
                          std::vector<std::vector<SbrPath>>& paths) {
    paths.assign(geometries.size(), {});
    if (geometries.empty()) return success();
    std::vector<SbrRow> rows;
    for (const SbrGeometry& geometry : geometries) {
      if (geometry.tx_m != geometry.rx_m)
        return failure(StatusCode::invalid_argument,
                       "SBR: evaluation is monostatic until synthesis takes exit points");
      if (!is_unit(geometry.up_direction))
        return failure(StatusCode::invalid_argument,
                       "SBR: up_direction must be finite and of unit length within 1e-9");
      if (!(geometry.frequency_hz > 0.0) || !std::isfinite(geometry.frequency_hz) ||
          !is_finite(geometry.tx_m))
        return failure(StatusCode::invalid_argument, "SBR: a geometry is not finite and positive");
      rows.push_back(
          {sdk_vector(geometry.tx_m),
           geometry.frequency_hz,
           sdk_vector(scaled(geometry.up_direction, 1.0 / norm(geometry.up_direction)))});
    }
    const std::size_t entries = rows.size() * candidate_count();
    internal::DeviceBuffer device_rows, slots, records;
    Status status = device_rows.reserve(rows.size() * sizeof(SbrRow));
    if (is_ok(status))
      status = slots.reserve(std::max<std::size_t>(entries, 1) * sizeof(SbrPathCarrier));
    if (is_ok(status))
      status = records.reserve(std::max<std::size_t>(entries, 1) * sizeof(SbrPathRecord));
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(device_rows.data(),
                                           rows.data(),
                                           rows.size() * sizeof(SbrRow),
                                           cudaMemcpyHostToDevice,
                                           state_->stream));
    if (!is_ok(status)) return status;
    std::vector<SbrRowSummary> summaries(rows.size());
    status = evaluate(static_cast<const SbrRow*>(device_rows.data()),
                      static_cast<int>(rows.size()),
                      controls,
                      curf::Vec3{0.0, 0.0, 0.0},
                      static_cast<SbrPathCarrier*>(slots.data()),
                      candidate_count(),
                      summaries.data(),
                      state_->stream,
                      static_cast<SbrPathRecord*>(records.data()));
    if (!is_ok(status) || entries == 0) return status;

    std::vector<SbrPathRecord> host_records(entries);
    std::vector<FaceSequence> sequences;
    status = cuda_status(cudaMemcpy(host_records.data(),
                                    records.data(),
                                    entries * sizeof(SbrPathRecord),
                                    cudaMemcpyDeviceToHost));
    if (is_ok(status)) status = candidates(sequences);
    if (!is_ok(status)) return status;
    for (std::size_t row = 0; row < rows.size(); ++row) {
      for (std::size_t candidate = 0; candidate < sequences.size(); ++candidate) {
        const SbrPathRecord& record = host_records[row * sequences.size() + candidate];
        if (!record.found) continue;
        SbrPath path{};
        path.bounce_order = sbr_math::sequence_order(sequences[candidate]);
        path.triangles.fill(-1);
        path.hit_points_m.fill(Vec3{});
        for (int face = 0; face < path.bounce_order; ++face) {
          path.triangles[face] = sequences[candidate].faces[face];
          path.hit_points_m[face] = host_vector(record.hit_points_m[face]);
        }
        path.path_length_m = record.path_length_m;
        path.exit_point_m = host_vector(record.exit_m);
        path.equivalent_point_m = host_vector(record.equivalent_m);
        path.amplitude = {record.amplitude.real(), record.amplitude.imag()};
        path.candidate = candidate;
        paths[row].push_back(path);
      }
    }
    return success();
  }

  Status sbr_paths(const TriangleMesh& mesh,
                   const std::vector<Material>& materials,
                   bool diffuse,
                   const SbrGeometry& geometry,
                   const SbrDiscoveryControls& discovery,
                   const SbrEvaluationControls& evaluation,
                   Tracer& tracer,
                   std::vector<SbrPath>& paths) {
    paths.clear();
    SbrSolver solver;
    Status status = solver.start(mesh, materials, diffuse, tracer);
    SbrDiscoveryReport report;
    if (is_ok(status)) status = solver.discover({geometry}, discovery, report);
    std::vector<std::vector<SbrPath>> rows;
    if (is_ok(status)) status = solver.paths({geometry}, evaluation, rows);
    if (is_ok(status)) paths = std::move(rows.front());
    return status;
  }

}  // namespace curf::complex_scene
