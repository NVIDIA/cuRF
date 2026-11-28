// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The scattering mechanism curf.complex_scene.scene_sbr: SBR over several mesh
 *        models at once, each posed per TX row by its own kinematics.
 *
 * Each block, the mechanism writes the PO tiles of every mesh, shadowed by every mesh, and
 * one carrier per candidate face sequence over the whole scene (stage/scene_carriers.hpp)
 * into the scatter stage's sink, in the per-TX scalar form of the po and sbr mechanisms.
 */
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <curf/contracts/validation.hpp>
#include <curf/core/diagnostics.hpp>
#include <curf/core/types.hpp>
#include <curf/simulation/sar/fd_sar_support.hpp>
#include <curf/simulator/runtime/capacity.hpp>
#include <curf/simulator/runtime/planning.hpp>
#include <curf_internal/json.hpp>
#include <limits>
#include <new>
#include <string>
#include <vector>

#include "carriers/equivalent_points.hpp"
#include "stage/carrier_checks.hpp"
#include "stage/mechanism.hpp"
#include "stage/models.hpp"
#include "stage/sbr_anchors.hpp"
#include "stage/scene_carriers.hpp"
#include "stage/schemas.hpp"
#include "stage/stage_support.hpp"

namespace curf::complex_scene {
  namespace {
    using internal::json_number;

    constexpr const char* kTypeName = "curf.complex_scene.scene_sbr";

    // Slots: the meshes (repeated, at least one), the surface (optional; any
    // IEnvironmentModel with elevation: a sea or a static surface), and the timeline and
    // platform that place every pulse for the discovery anchors.
    constexpr ModelSlotInfo kSceneSlots[] = {{"meshes", kMeshInterface, 1, 0, 0, false, true},
                                             {"surface", "IEnvironmentModel", 1, 0, 0, true, false},
                                             {"timeline", "ITimeline", 1, 0, 0},
                                             {"platform", "IKinematics", 1, 0, 0}};
    constexpr std::uint32_t kMeshesSlot = 0;
    constexpr std::uint32_t kSurfaceSlot = 1;
    constexpr std::uint32_t kTimelineSlot = 2;
    constexpr std::uint32_t kPlatformSlot = 3;

    // Reusable once its earlier GPU work completes, as the po and sbr mechanisms.
    constexpr ModelInfo scene_info() noexcept {
      return {kTypeName, "IScatteringMechanism", 1, 1, 0, ReusePolicy::gpu_complete};
    }

    // The scene's own controls beyond sbr's.
    struct SceneControls {
      double anchor_max_s = 0.0;  // 0: no time rule
      bool diagnostics = false;

      // Throws ParamError on an invalid configuration.
      explicit SceneControls(const Params& params) {
        const Params* anchor_max = find(params, "anchor_max_s");
        if (anchor_max != nullptr && anchor_max->kind != ParamKind::null) {
          anchor_max_s = number(*anchor_max);
          require(anchor_max_s > 0.0, "complex scene scene_sbr anchor_max_s must be > 0");
        }
        const Params* diagnostics_value = find(params, "diagnostics");
        if (diagnostics_value != nullptr && diagnostics_value->kind != ParamKind::null) {
          require(diagnostics_value->kind == ParamKind::boolean,
                  "complex scene scene_sbr diagnostics must be true or false");
          diagnostics = diagnostics_value->value.boolean;
        }
      }
    };

    // Borrows the mesh models, the timeline and the platform from the pipeline. Carriers
    // are written into the sink's reservation; the scene's tiles, paths and device scratch
    // live in carriers_, which evaluate mutates behind its own events (the mechanism is
    // reused only after its earlier GPU work completes).
    class SceneMechanism final : public IScatteringMechanism,
                                 public IModelBinder,
                                 public IStagePlanning {
      SolverSettings solver_;
      SceneControls controls_;
      SurfacePatchSettings surface_settings_;
      std::vector<const MeshModel*> meshes_;
      const ITimeline* timeline_ = nullptr;
      const IKinematics* platform_ = nullptr;
      mutable SceneCarriers carriers_;
      // The collection's looks and discovery anchors (plan_collection).
      CollectionLooks looks_;
      std::vector<std::int64_t> anchor_indices_;
      double anchor_coverage_rad_ = 0.0;
      bool collection_planned_ = false;
      std::uint64_t scenario_id_ = 0;
      std::uint64_t scene_version_ = 0;
      ScenePoint reference_anchor_m_{};
      std::int32_t selected_transmissions_ = kMaximumWindows;
      bool bound_ = false, selected_shape_ = false, prepared_ = false;

      // One info line with the discovery's outcome, as JSON (diagnostics only): the anchors'
      // transmission indices and the candidates within one mesh or across meshes.
      void log_diagnostics(const std::vector<std::int64_t>& anchor_indices,
                           double coverage_rad,
                           const std::vector<FaceSequence>& candidates) const noexcept {
        try {
          // Path types: within one mesh, across meshes, and with a surface bounce.
          std::size_t cross_mesh = 0;
          std::size_t with_surface = 0;
          for (const FaceSequence& candidate : candidates) {
            const int order = sbr_math::sequence_order(candidate);
            bool crosses = false;
            bool surface = false;
            std::uint32_t first_mesh = SceneSbrSolver::kSurfaceMesh;
            for (int face = 0; face < order; ++face) {
              const std::uint32_t mesh = carriers_.face_mesh(candidate.faces[face]);
              if (mesh == SceneSbrSolver::kSurfaceMesh) {
                surface = true;
                continue;
              }
              if (first_mesh == SceneSbrSolver::kSurfaceMesh) first_mesh = mesh;
              crosses = crosses || mesh != first_mesh;
            }
            cross_mesh += crosses ? 1 : 0;
            with_surface += surface ? 1 : 0;
          }
          const std::string surface_fields = carriers_.surface_diagnostics(anchor_indices);
          std::string indices;
          for (const std::int64_t index : anchor_indices)
            indices += (indices.empty() ? "" : ",") + std::to_string(index);
          const SbrDiscoveryReport& report = carriers_.discovery_report();
          std::string seconds;
          for (const double value : report.anchor_seconds)
            seconds += (seconds.empty() ? "" : ",") + json_number(value);
          log(LogLevel::info,
              "complex_scene scene_sbr diagnostics {\"anchors\":[" + indices + "]" +
                  ",\"anchor_count\":" + std::to_string(anchor_indices.size()) +
                  ",\"coverage_radius_rad\":" + json_number(coverage_rad) +
                  ",\"anchor_max_s\":" + json_number(controls_.anchor_max_s) +
                  ",\"meshes\":" + std::to_string(meshes_.size()) + ",\"candidates\":" +
                  std::to_string(candidates.size()) + ",\"candidates_within_one_mesh\":" +
                  std::to_string(candidates.size() - cross_mesh) +
                  ",\"candidates_across_meshes\":" + std::to_string(cross_mesh) +
                  ",\"candidates_with_surface\":" + std::to_string(with_surface) +
                  ",\"slots\":" + std::to_string(solver_.max_paths_per_row()) + ",\"slots_used\":" +
                  std::to_string(carriers_.slots_used()) + ",\"anchor_seconds\":[" + seconds + "]" +
                  (surface_fields.empty() ? std::string() : "," + surface_fields) + "}");
        } catch (...) {  // NOLINT(bugprone-empty-catch): logging is best effort.
        }
      }

      // The SAR support of every mesh's tiles and of the row's paths (see the po and sbr
      // mechanisms), for every TX row.
      Status check_sar_support(const PulseBlock& pulse) const noexcept {
        const bool empty_scene = carriers_.carrier_count() == 0;
        for (int tx_row = 0; tx_row < pulse.header.tx_count; ++tx_row) {
          fd_sar::Row row{};
          double lower_s = 0.0;
          double upper_s = 0.0;
          Status status = check_sar_row(pulse, tx_row, empty_scene, row, lower_s, upper_s);
          if (!is_ok(status)) return status;
          if (empty_scene) continue;
          for (std::size_t mesh = 0; mesh < carriers_.mesh_count() && is_ok(status); ++mesh) {
            const MeshCarrierScene& member = carriers_.member(mesh);
            if (member.tile_count() == 0) continue;
            const ScenePoint center_m = member.bounding_center(tx_row);
            status = fd_sar::validate_sphere(row,
                                             {center_m.x_m, center_m.y_m, center_m.z_m},
                                             checked_radius_m(center_m, member.bounding_radius_m()),
                                             lower_s,
                                             upper_s);
          }
          if (is_ok(status) && carriers_.path_summary(tx_row).paths > 0)
            status = check_path_support(row,
                                        carriers_.row_origin(tx_row),
                                        carriers_.path_summary(tx_row),
                                        lower_s,
                                        upper_s);
          if (!is_ok(status)) return status;
        }
        return success();
      }

      // Every mesh's tile sphere and the row's paths against the row's TX and its own
      // receive window (monostatic): representable positions and speeds, positive legs.
      Status check_geometry(const PulseBlock& pulse) const noexcept {
        Status status =
            (pulse.header.presence & kHasSarGroup) ? check_sar_support(pulse) : success();
        if (!is_ok(status) || carriers_.carrier_count() == 0) return status;
        const auto* tx_positions_m = static_cast<const double*>(pulse.tx.TxPos.data);
        const auto* rx_positions_m = static_cast<const double*>(pulse.windows.RcvPos.data);
        for (int tx_row = 0; tx_row < pulse.header.tx_count; ++tx_row) {
          const double* tx_m = tx_positions_m + 3 * std::ptrdiff_t{tx_row};
          const double* rx_m =
              rx_positions_m + 3 * std::ptrdiff_t{receive_window_for_emission(pulse, tx_row)};
          for (std::size_t mesh = 0; mesh < carriers_.mesh_count(); ++mesh) {
            const MeshCarrierScene& member = carriers_.member(mesh);
            if (member.tile_count() == 0) continue;
            const ScenePoint center_m = member.bounding_center(tx_row);
            const double radius_m = checked_radius_m(center_m, member.bounding_radius_m());
            // A tile carrier's speed is at most |v| + |w| times its farthest lever: the tile
            // sphere grown by one tile (diffuse points lie on the tiles).
            const MeshRowPose& pose = member.row_pose(tx_row);
            const double speed_bound_m_s = rigid_speed_bound_m_s(
                pose,
                body_lever_m(pose, center_m) + radius_m + solver_.max_tile_m());
            if (!(speed_bound_m_s <= std::numeric_limits<float>::max()))
              return invalid("complex scene carrier position or velocity is not representable");
            status = check_mesh_point(center_m, radius_m, tx_m, rx_m, reference_anchor_m_);
            if (!is_ok(status)) return status;
          }
          if (carriers_.path_summary(tx_row).paths > 0) {
            if (!(carriers_.path_speed_bound_m_s(tx_row) <= std::numeric_limits<float>::max()))
              return invalid("complex scene carrier position or velocity is not representable");
            status =
                check_path_points(tx_m, rx_m, carriers_.path_summary(tx_row), reference_anchor_m_);
            if (!is_ok(status)) return status;
          }
        }
        return success();
      }

      // Once, at discovery with a memory plan or else at prepare, when every bound model is
      // prepared: the looks over the collection, the surface's kind and statistics (they set
      // the default anchor_max_s), the discovery anchors in every mesh's frame, and the
      // surface patches with their memory rows.
      Status plan_collection(const RunContext& run) noexcept {
        if (collection_planned_) return success();
        for (const MeshModel* mesh : meshes_)
          if (!mesh->prepared()) return invalid("complex scene mesh model is not prepared");
        // A mesh moved by an environment must move on the scene's surface, a layer over a
        // sea (a wake) counting as its root sea; every model is bound now. The message names a
        // sea when the mesh's environment is one (it has orbital velocity), as for a seakeeping
        // hull.
        if (const IEnvironmentModel* surface = carriers_.surface().model())
          for (const MeshModel* mesh : meshes_)
            if (const auto* source = dynamic_cast<const IEnvironmentSource*>(mesh->kinematics()))
              if (source->environment() != nullptr &&
                  (root_environment(surface) == nullptr ||
                   root_environment(source->environment()) != root_environment(surface)))
                return invalid((source->environment()->fields() & kEnvOrbitalVelocity) != 0
                                   ? "complex scene scene_sbr: a hull's seakeeping sea differs "
                                     "from the scene's surface; bind one sea to both"
                                   : "complex scene scene_sbr: a mesh's environment differs "
                                     "from the scene's surface; bind one surface to both");
        Status status = collection_looks(*timeline_, *platform_, meshes_.front()->epoch(), looks_);
        if (is_ok(status)) status = carriers_.prepare_surface(run, looks_);
        // With a moving surface, anchors also follow its evolution: T_min / 40 unless set.
        if (is_ok(status) && controls_.anchor_max_s == 0.0)
          controls_.anchor_max_s = carriers_.surface().default_anchor_max_s();
        if (is_ok(status))
          status = scene_discovery_anchors(looks_,
                                           meshes_,
                                           solver_.discovery_anchors(),
                                           solver_.discovery_coverage_rad(),
                                           controls_.anchor_max_s,
                                           anchor_indices_,
                                           anchor_coverage_rad_);
        if (is_ok(status)) status = carriers_.plan_surface(looks_, anchor_indices_);
        collection_planned_ = is_ok(status);
        return status;
      }

     public:
      // Throws ParamError on invalid params.
      explicit SceneMechanism(const Params& params)
          : solver_(params, SolverMethod::sbr), controls_(params), surface_settings_(params) {}

      ModelInfo info() const noexcept override { return scene_info(); }

      // Bind the meshes, timeline, platform and the optional surface, and split every mesh
      // into its tiles: the tiles fix the carrier count and the private memory. With a
      // surface, every mesh must be closed.
      Status bind(const ModelBindings& bindings) noexcept override {
        if (bound_ || prepared_) return invalid("complex scene mechanism is already bound");
        bound_ = true;
        IEnvironmentModel* surface = nullptr;
        if (IModel* bound_surface = bindings.at(kSurfaceSlot)) {
          surface = dynamic_cast<IEnvironmentModel*>(bound_surface);
          if (!surface)
            return invalid("complex scene scene_sbr's surface must be an IEnvironmentModel");
        }
        timeline_ = dynamic_cast<const ITimeline*>(bindings.at(kTimelineSlot));
        platform_ = dynamic_cast<const IKinematics*>(bindings.at(kPlatformSlot));
        if (!timeline_ || !platform_)
          return invalid("complex scene scene_sbr needs the timeline and platform models");
        const std::size_t count = bindings.size(kMeshesSlot);
        if (count == 0) return invalid("complex scene scene_sbr needs at least one mesh model");
        try {
          for (std::size_t index = 0; index < count; ++index) {
            const MeshModel* mesh = MeshModel::bound(bindings.at(kMeshesSlot, index));
            if (!mesh)
              return invalid("complex scene scene_sbr meshes must be complex_scene meshes");
            if (mesh->source() != SceneSource::mesh)
              return invalid("curf.complex_scene.scene_sbr needs meshes, not targets");
            if (mesh->mesh().triangles.empty())
              return invalid("curf.complex_scene.scene_sbr needs every mesh to have triangles");
            // The waterline (or ground line) is wherever a mesh meets the surface, so with a
            // surface every mesh must be closed.
            if (surface != nullptr) {
              const std::size_t open_edges = mesh->open_edges();
              if (open_edges > 0) {
                log(LogLevel::error,
                    "complex scene scene_sbr: mesh id " + std::to_string(mesh->mesh_id()) +
                        " has " + std::to_string(open_edges) +
                        " open edges (used by one face only)");
                return invalid(
                    "complex scene scene_sbr with a surface needs closed meshes: a mesh has open "
                    "edges, so it is not closed");
              }
            }
            meshes_.push_back(mesh);
          }
        } catch (const std::bad_alloc&) {
          return failure(StatusCode::out_of_memory, "complex scene binding allocation failed");
        }
        Status status = carriers_.bind_surface(surface, surface_settings_);
        // With a surface: its discovery and slot defaults; without one the slots
        // must be given.
        if (is_ok(status) && surface != nullptr) solver_.use_surface_defaults();
        if (is_ok(status) && solver_.max_paths_per_row() == 0)
          status = invalid("complex scene scene_sbr needs max_paths_per_row without a surface");
        if (is_ok(status)) status = carriers_.plan(meshes_, solver_);
        return status;
      }

      // One sub-batch of N carriers per TX row: every mesh's tiles and diffuse points plus
      // max_paths_per_row.
      Status capacity(MechanismCapacity& out) const noexcept override {
        if (meshes_.empty()) return invalid("complex scene mechanism is not bound");
        const std::size_t carriers = carriers_.carrier_count();
        if (carriers > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
          return unsupported("complex scene carrier count is not representable");
        out = {static_cast<std::int64_t>(carriers), 1};
        return success();
      }

      // The tracer's exact size and the surface's patches need CUDA and the prepared models, so
      // they are found here, before the planner reads the final allocation rows.
      Status discover(const RunContext& run) noexcept override {
        if (meshes_.empty() || prepared_)
          return invalid("complex scene mechanism discovery differs");
        const Status status = carriers_.estimate_tracer();
        return is_ok(status) ? plan_collection(run) : status;
      }

      Status planning_info(PlanningStageInfo& out) const noexcept override {
        PlanningStageInfo value{};
        value.private_allocations = carriers_.allocations().data();
        value.private_count = carriers_.allocations().size();
        value.maximum_windows = kMaximumWindows;
        out = value;
        return success();
      }

      // Reserve rows for every emission in a block, including simultaneous TXs.
      Status select_shape(PlanShape shape) noexcept override {
        if (selected_shape_ || shape.windows < 1 || shape.windows > kMaximumWindows ||
            shape.transmissions < shape.windows || shape.transmissions > kMaximumWindows)
          return unsupported("complex scene planning requires a bounded zero-halo shape");
        selected_transmissions_ = shape.transmissions;
        selected_shape_ = true;
        return success();
      }

      // Adopt the run's scene identity and reference anchor, plan the collection (unless
      // discovery did), then build the tracer and device storage and discover the candidates
      // at the anchors. Host arithmetic needs round-to-nearest.
      Status prepare(const RunContext& run) noexcept override {
        if (meshes_.empty() || prepared_) return invalid("complex scene mechanism setup differs");
        if (run.device != 0 || !run.scene || std::fegetround() != FE_TONEAREST)
          return invalid("complex scene needs a scene, device zero and round-to-nearest");
        Status status = validate(*run.scene);
        if (!is_ok(status)) return status;
        const double* anchor_m = run.scene->frame.reference_anchor;
        for (int j = 0; j < 3; ++j)
          if (!std::isfinite(anchor_m[j]))
            return invalid("complex scene frame anchor is nonfinite");
        reference_anchor_m_ = {anchor_m[0], anchor_m[1], anchor_m[2]};

        status = plan_collection(run);
        if (is_ok(status))
          status = carriers_.prepare(solver_,
                                     selected_transmissions_,
                                     selected_shape_,
                                     looks_,
                                     anchor_indices_,
                                     anchor_coverage_rad_);
        if (!is_ok(status)) return status;
        if (controls_.diagnostics) {
          std::vector<FaceSequence> candidates;
          if (is_ok(carriers_.candidates(candidates)))
            log_diagnostics(anchor_indices_, anchor_coverage_rad_, candidates);
        }
        scenario_id_ = run.scene->scenario_id;
        scene_version_ = run.scene->version;
        prepared_ = true;
        return success();
      }

      // Only checks the scene identity; the collection work happened at prepare.
      Status prepare_collection(const SceneSnapshot& scene,
                                const CollectionLookahead& /*lookahead*/,
                                const ExecCtx& /*ctx*/) noexcept override {
        if (!prepared_ || scene.scenario_id != scenario_id_ || scene.version != scene_version_)
          return invalid("complex scene collection scene differs");
        return success();
      }

      // Check the block, pose the scene, evaluate its paths, check the geometry and the work
      // limits; then reserve one sub-batch, fill it on ctx.stream and submit it.
      Status evaluate(const PulseBlock& pulse,
                      const SceneSnapshot& scene,
                      ICarrierSink& sink,
                      const ExecCtx& ctx) const noexcept override {
        if (!prepared_) return invalid("complex scene mechanism is not prepared");
        Status status = validate(pulse);
        if (!is_ok(status)) return status;
        if (scene.scenario_id != scenario_id_ || scene.version != scene_version_ ||
            pulse.header.scenario_id != scenario_id_ ||
            pulse.header.scene_version != scene_version_)
          return invalid("complex scene block scene differs from the run scene");
        if (pulse.header.tx_count < 0 || pulse.header.window_count > kMaximumWindows ||
            ((pulse.header.presence & kHasSarGroup) &&
             pulse.header.tx_count != pulse.header.window_count))
          return unsupported("complex scene transmission/window counts differ");
        if (has_receive_history(pulse))
          return unsupported("complex scene does not support receive history yet");
        if (pulse.header.tx_count > carriers_.row_capacity())
          return failure(StatusCode::work_limit,
                         "complex scene mesh block has more TX rows than its planned rows hold");

        status = carriers_.compute_poses(pulse);
        if (is_ok(status)) status = carriers_.compute_paths(pulse.header.tx_count);
        if (is_ok(status)) status = check_geometry(pulse);
        if (!is_ok(status)) return status;

        // N carriers and N * T paths per block, f64 positions and c64 amplitudes per row.
        const std::int64_t tx_count = pulse.header.tx_count;
        const auto carrier_count = static_cast<std::int64_t>(carriers_.carrier_count());
        if (ctx.limits) {
          const std::int64_t total = carrier_count * tx_count;
          status = check_work_limits(
              *ctx.limits,
              carrier_count,
              total,
              total * static_cast<std::int64_t>(sizeof(double) * 3 + sizeof(c64)));
          if (!is_ok(status)) return status;
        }

        CarrierBatchHeader header{};
        header.contract = kCarrierBatchId;
        header.block_index = static_cast<std::uint64_t>(pulse.header.block_index);
        header.mechanism_id = 1;
        header.presence = kHasVelocity | kHasLabels;
        header.layout = CarrierLayout::per_tx;
        header.freq_dep = FreqDep::none;
        header.end_of_block = 1;
        header.amp_form = AmpForm::scalar_identity;
        header.n_tx = pulse.header.tx_count;
        header.n_ch = 1;
        header.n_carriers = static_cast<std::int32_t>(carrier_count);
        header.n_pol = 1;
        header.n_terms = 1;
        CarrierReservation reservation{};
        status = sink.reserve(header, {}, &reservation, ctx);
        if (!is_ok(status)) return status;

        status = cuda_status(cudaMemcpyAsync(reservation.arrays.anchor.data,
                                             pulse.device.anchor.data,
                                             3 * sizeof(double),
                                             cudaMemcpyDeviceToDevice,
                                             ctx.stream));
        if (is_ok(status))
          status = carriers_.write(reservation.arrays,
                                   static_cast<std::size_t>(tx_count),
                                   reference_anchor_m_,
                                   ctx.stream);
        if (!is_ok(status)) {
          const Status cancel = sink.cancel(reservation.token, ctx);
          return is_ok(cancel) ? status : cancel;
        }
        return sink.submit(header, reservation.token, ctx);
      }
    };

    Status create(void* /*state*/, const Params& params, IModel*& out) noexcept {
      return create_model<SceneMechanism>(out, params);
    }
  }  // namespace

  Status register_scene_mechanism(Registry& registry) noexcept {
    return registry.add_model(
        {scene_info(), &scene_sbr_schema(), {nullptr, &create, delete_model}, {}, kSceneSlots, 4});
  }
}  // namespace curf::complex_scene
