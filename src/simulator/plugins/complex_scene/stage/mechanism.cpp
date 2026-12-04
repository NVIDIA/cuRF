// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The complex-scene scattering mechanisms curf.complex_scene.points, .po, .sbr and
 *        .table.
 *
 * Each block, a mechanism writes one equivalent-point carrier per contribution and
 * TX row into the scatter stage's sink, in the per-TX scalar form of
 * curf.simulation.scattering.points: point targets for points, posed mesh tiles and SBR
 * paths (stage/mesh_carrier_scene.hpp) for po and sbr, a table bin's posed centers
 * (stage/table_carriers.hpp) for table. The scatter stage then
 * applies the antennas and propagation. Mesh memory is declared to the runtime
 * planner through IStagePlanning.
 */
#include "stage/mechanism.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <curf/contracts/validation.hpp>
#include <curf/core/diagnostics.hpp>
#include <curf/core/types.hpp>
#include <curf/simulation/sar/fd_sar_support.hpp>
#include <curf/simulator/runtime/capacity.hpp>
#include <curf/simulator/runtime/planning.hpp>
#include <limits>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "carriers/equivalent_points.hpp"
#include "stage/carrier_checks.hpp"
#include "stage/mesh_carrier_scene.hpp"
#include "stage/models.hpp"
#include "stage/sbr_anchors.hpp"
#include "stage/schemas.hpp"
#include "stage/stage_support.hpp"
#include "stage/table_carriers.hpp"

namespace curf::complex_scene {
  namespace {
    // Slots: every method binds the mesh model; sbr also binds the timeline and
    // platform that place every pulse of the collection, to discover its
    // candidates at their anchor transmissions before the first block.
    constexpr ModelSlotInfo kMeshSlots[] = {{"scene", kMeshInterface, 1, 0, 0}};
    constexpr ModelSlotInfo kSbrSlots[] = {{"scene", kMeshInterface, 1, 0, 0},
                                           {"timeline", "ITimeline", 1, 0, 0},
                                           {"platform", "IKinematics", 1, 0, 0}};
    // table also binds the waveform, whose bandwidth it checks against the table's.
    constexpr ModelSlotInfo kTableSlots[] = {{"scene", kMeshInterface, 1, 0, 0},
                                             {"timeline", "ITimeline", 1, 0, 0},
                                             {"platform", "IKinematics", 1, 0, 0},
                                             {"waveform", "IWaveform", 1, 0, 0}};
    constexpr std::uint32_t kSceneSlot = 0;
    constexpr std::uint32_t kTimelineSlot = 1;
    constexpr std::uint32_t kPlatformSlot = 2;
    constexpr std::uint32_t kWaveformSlot = 3;

    constexpr const char* type_name(SolverMethod method) noexcept {
      return method == SolverMethod::points ? "curf.complex_scene.points"
             : method == SolverMethod::po   ? "curf.complex_scene.po"
             : method == SolverMethod::sbr  ? "curf.complex_scene.sbr"
                                            : "curf.complex_scene.table";
    }

    // A mechanism is reusable once its earlier GPU work completes: its scratch
    // is reused across blocks behind its own events and never escapes.
    constexpr ModelInfo mechanism_info(SolverMethod method) noexcept {
      return {type_name(method), "IScatteringMechanism", 1, 1, 0, ReusePolicy::gpu_complete};
    }

    // Squared distance (m^2) from a scene position to row `row` of an f64 [N, 3] view.
    double squared_range(const double (&position_m)[3], const double* rows_m, int row) noexcept {
      double range_squared = 0;
      for (int j = 0; j < 3; ++j) {
        const double delta_m = position_m[j] - rows_m[3 * row + j];
        range_squared += delta_m * delta_m;
      }
      return range_squared;
    }

    // The equivalent point of one target at elapsed_s: a point target is a
    // single-bounce contribution, so the point is its scene position.
    ScenePoint target_equivalent_point(const TargetState& state) noexcept {
      return single_bounce_equivalent_point(
          {state.position_m[0], state.position_m[1], state.position_m[2]});
    }

    // Borrows the mesh model and, for sbr, the timeline and platform from the
    // pipeline. Carriers are written into the sink's reservation; the mesh
    // methods (po, sbr) own their tiles, paths and device scratch in
    // mesh_carriers_, which evaluate mutates behind its own events (the
    // mechanism is reused only after its earlier GPU work completes).
    class Mechanism final : public IScatteringMechanism,
                            public IModelBinder,
                            public IStagePlanning,
                            public ICollectionStart,
                            public IParamUpdateModel {
      SolverSettings solver_;
      const MeshModel* mesh_ = nullptr;
      const ITimeline* timeline_ = nullptr;
      const IKinematics* platform_ = nullptr;
      const IWaveform* waveform_ = nullptr;
      mutable MeshCarrierScene mesh_carriers_;
      mutable TableCarrierScene table_carriers_;
      std::uint64_t scenario_id_ = 0;
      std::uint64_t scene_version_ = 0;
      ScenePoint reference_anchor_m_{};
      // Target list: the bound bodies' poses at the TX row being evaluated. The host
      // checks and writes run one row at a time on the stage's thread.
      mutable std::vector<BodyState> bodies_;
      std::int32_t selected_transmissions_ = kMaximumWindows;
      bool selected_shape_ = false, prepared_ = false;

      // Methods po and sbr: carriers from a posed mesh rather than a target list.
      bool uses_mesh() const noexcept {
        return solver_.method() == SolverMethod::po || solver_.method() == SolverMethod::sbr;
      }
      // Method table: carriers from a posed table bin.
      bool uses_table() const noexcept { return solver_.method() == SolverMethod::table; }

      // A TX row's time for the target list: elapsed_s since the model epoch, and every
      // bound body's pose at that time in bodies_.
      Status target_time(const PulseBlock& pulse,
                         double tx_time_s,
                         double& elapsed_s) const noexcept {
        Status status = mesh_->elapsed_seconds(pulse.header.epoch, tx_time_s, elapsed_s);
        if (is_ok(status) && !bodies_.empty())
          status = mesh_->body_states(pulse.header.epoch, tx_time_s, bodies_.data());
        return status;
      }

      std::size_t scene_carrier_count() const noexcept {
        return uses_table()  ? table_carriers_.carrier_count()
               : uses_mesh() ? mesh_carriers_.carrier_count()
                             : mesh_->target_count();
      }

      double checked_radius_m(const ScenePoint& center_m) const noexcept {
        return complex_scene::checked_radius_m(center_m, mesh_carriers_.bounding_radius_m());
      }

      // One info line with the discovery's outcome, as JSON: what the controls bought.
      void log_discovery(const std::vector<std::int64_t>& anchor_indices,
                         double coverage_rad) const noexcept {
        try {
          const SbrDiscoveryReport& report = mesh_carriers_.path_slots().discovery_report();
          std::string seconds, indices;
          for (const double value : report.anchor_seconds)
            seconds += (seconds.empty() ? "" : ",") + std::to_string(value);
          for (const std::int64_t index : anchor_indices)
            indices += (indices.empty() ? "" : ",") + std::to_string(index);
          const auto coverage_text = [](double value) {
            char text[32];
            std::snprintf(text, sizeof(text), "%.17g", value);
            return std::string(text);
          };
          log(LogLevel::info,
              "complex_scene SBR discovery {\"anchors\":[" + indices + "]" +
                  ",\"anchor_count\":" + std::to_string(anchor_indices.size()) +
                  ",\"coverage_radius_rad\":" + coverage_text(coverage_rad) +
                  ",\"candidates\":" + std::to_string(report.candidates) +
                  ",\"slots\":" + std::to_string(mesh_carriers_.path_slots().slot_count()) +
                  ",\"transmitter_grid_only\":" + std::to_string(report.transmitter_grid_only) +
                  ",\"transmitter_seeds_only\":" + std::to_string(report.transmitter_seeds_only) +
                  ",\"transmitter_grid_and_seeds\":" +
                  std::to_string(report.transmitter_grid_and_seeds) + ",\"receiver_only\":" +
                  std::to_string(report.receiver_only) + ",\"anchor_seconds\":[" + seconds + "]}");
        } catch (...) {  // NOLINT(bugprone-empty-catch): logging is best effort.
        }
      }

      // The mesh form of the SAR support check, O(T) rather than O(N T): the sphere
      // around every tile centroid (unused path slots included), then the delay sphere of
      // the row's SBR equivalent points. Conservative: a sphere that crosses the support
      // is refused even when no point does.
      Status check_mesh_sar_row(const fd_sar::Row& row,
                                int tx_row,
                                double lower_s,
                                double upper_s) const noexcept {
        const ScenePoint center_m = mesh_carriers_.bounding_center(tx_row);
        Status status = fd_sar::validate_sphere(row,
                                                {center_m.x_m, center_m.y_m, center_m.z_m},
                                                checked_radius_m(center_m),
                                                lower_s,
                                                upper_s);
        if (is_ok(status) && mesh_carriers_.has_paths() &&
            mesh_carriers_.path_summary(tx_row).paths > 0)
          status = check_path_support(row,
                                      mesh_carriers_.bounding_center(tx_row),
                                      mesh_carriers_.path_summary(tx_row),
                                      lower_s,
                                      upper_s);
        return status;
      }

      // The mesh form of the geometry check, O(T): the sphere around the tiles and each
      // SBR path against the row's TX and its own receive window (monostatic).
      Status check_mesh_geometry(const PulseBlock& pulse) const noexcept {
        const auto* tx_positions_m = static_cast<const double*>(pulse.tx.TxPos.data);
        const auto* rx_positions_m = static_cast<const double*>(pulse.windows.RcvPos.data);
        for (int tx_row = 0; tx_row < pulse.header.tx_count; ++tx_row) {
          const double* tx_m = tx_positions_m + 3 * std::ptrdiff_t{tx_row};
          const double* rx_m =
              rx_positions_m + 3 * std::ptrdiff_t{receive_window_for_emission(pulse, tx_row)};
          const ScenePoint center_m = mesh_carriers_.bounding_center(tx_row);
          // Every carrier's speed is at most |v| + |w| times its farthest lever: the tile
          // sphere grown by one tile (diffuse points lie on the tiles), or an SBR path's
          // equivalent point at half the path length from the TX.
          const MeshRowPose& pose = mesh_carriers_.row_pose(tx_row);
          double lever_m =
              body_lever_m(pose, center_m) + checked_radius_m(center_m) + solver_.max_tile_m();
          if (mesh_carriers_.has_paths() && mesh_carriers_.path_summary(tx_row).paths > 0)
            lever_m = std::max(lever_m,
                               body_lever_m(pose, {tx_m[0], tx_m[1], tx_m[2]}) +
                                   0.5 * mesh_carriers_.path_summary(tx_row).longest_path_m);
          const double speed_bound_m_s = rigid_speed_bound_m_s(pose, lever_m);
          if (!(speed_bound_m_s <= std::numeric_limits<float>::max()))
            return invalid("complex scene carrier position or velocity is not representable");
          Status status = check_mesh_point(center_m,
                                           checked_radius_m(center_m),
                                           tx_m,
                                           rx_m,
                                           reference_anchor_m_);
          if (is_ok(status) && mesh_carriers_.has_paths() &&
              mesh_carriers_.path_summary(tx_row).paths > 0)
            status = check_path_points(tx_m,
                                       rx_m,
                                       mesh_carriers_.path_summary(tx_row),
                                       reference_anchor_m_);
          if (!is_ok(status)) return status;
        }
        return success();
      }

      // The table form of the geometry check, O(T W): the sphere around the bin's centers
      // against each row's TX and every window that may read it (with receive history, every
      // window), and the monostatic geometry the table describes: no receive position more
      // than kTableBistaticLimitRad from the TX as seen from the sphere's center.
      Status check_table_geometry(const PulseBlock& pulse) const noexcept {
        const auto* tx_positions_m = static_cast<const double*>(pulse.tx.TxPos.data);
        const auto* rx_positions_m = static_cast<const double*>(pulse.windows.RcvPos.data);
        const bool history = has_receive_history(pulse);
        for (int tx_row = 0; tx_row < pulse.header.tx_count; ++tx_row) {
          const double* tx_m = tx_positions_m + 3 * std::ptrdiff_t{tx_row};
          const ScenePoint center_m = table_carriers_.bounding_center(tx_row);
          const double radius_m =
              complex_scene::checked_radius_m(center_m, table_carriers_.bounding_radius_m());
          const MeshRowPose& pose = table_carriers_.row_pose(tx_row);
          const double speed_bound_m_s =
              rigid_speed_bound_m_s(pose, body_lever_m(pose, center_m) + radius_m);
          if (!(speed_bound_m_s <= std::numeric_limits<float>::max()))
            return invalid("complex scene carrier position or velocity is not representable");
          const int first = history ? 0 : receive_window_for_emission(pulse, tx_row);
          const int last = history ? pulse.header.window_count : first + 1;
          for (int window = first; window < last; ++window) {
            const double* rx_m = rx_positions_m + 3 * std::ptrdiff_t{window};
            Status status = check_mesh_point(center_m, radius_m, tx_m, rx_m, reference_anchor_m_);
            if (!is_ok(status)) return status;
            const double c[3] = {center_m.x_m, center_m.y_m, center_m.z_m};
            double to_tx[3], to_rx[3];
            for (int j = 0; j < 3; ++j) {
              to_tx[j] = tx_m[j] - c[j];
              to_rx[j] = rx_m[j] - c[j];
            }
            const double cosine =
                (to_tx[0] * to_rx[0] + to_tx[1] * to_rx[1] + to_tx[2] * to_rx[2]) /
                (std::hypot(to_tx[0], to_tx[1], to_tx[2]) *
                 std::hypot(to_rx[0], to_rx[1], to_rx[2]));
            if (!(cosine >= std::cos(kTableBistaticLimitRad)))
              return unsupported(
                  "complex scene table targets are monostatic: a receive position is more than "
                  "1 degree from the transmit position as seen from the target");
          }
        }
        return success();
      }

      // Copied from the point path (Points::evaluate, scattering_kernels.cu):
      // each FD row's scalars must describe ideal vacuum and the SRP Doppler,
      // and every equivalent point's certified delay must lie inside
      // [TOA1, TOA2]. An empty scene must declare zero support.
      Status check_sar_support(const PulseBlock& pulse) const noexcept {
        const auto* tx_times_s = static_cast<const double*>(pulse.tx.TxTime.data);
        for (int tx_row = 0; tx_row < pulse.header.tx_count; ++tx_row) {
          fd_sar::Row row{};
          double lower_s = 0.0;
          double upper_s = 0.0;
          Status status =
              check_sar_row(pulse, tx_row, scene_carrier_count() == 0, row, lower_s, upper_s);
          if (!is_ok(status)) return status;

          if (uses_table()) {
            if (scene_carrier_count() == 0) continue;
            const ScenePoint center_m = table_carriers_.bounding_center(tx_row);
            status = fd_sar::validate_sphere(
                row,
                {center_m.x_m, center_m.y_m, center_m.z_m},
                complex_scene::checked_radius_m(center_m, table_carriers_.bounding_radius_m()),
                lower_s,
                upper_s);
            if (!is_ok(status)) return status;
            continue;
          }
          if (uses_mesh()) {
            if (scene_carrier_count() == 0) continue;
            status = check_mesh_sar_row(row, tx_row, lower_s, upper_s);
            if (!is_ok(status)) return status;
            continue;
          }

          double elapsed_s = 0;
          status = target_time(pulse, tx_times_s[tx_row], elapsed_s);
          if (!is_ok(status)) return status;
          for (std::size_t index = 0; index < mesh_->target_count(); ++index) {
            const ScenePoint equivalent_m =
                target_equivalent_point(mesh_->target_state(index, elapsed_s, bodies_.data()));
            const fd_sar::Point point =
                fd_sar::singletons({equivalent_m.x_m, equivalent_m.y_m, equivalent_m.z_m});
            status = fd_sar::validate_point(row, point, lower_s, upper_s, true);
            if (!is_ok(status)) return status;
          }
        }
        return success();
      }

      // Check every source time, carrier and propagation leg before any
      // output is written: finite positions, carrier-representable values and
      // positive TX and RX ranges. A point target is checked against every
      // window; a mesh, which is monostatic, by check_mesh_geometry.
      Status check_geometry(const PulseBlock& pulse) const noexcept {
        Status status =
            (pulse.header.presence & kHasSarGroup) ? check_sar_support(pulse) : success();
        if (!is_ok(status)) return status;
        if (uses_table())
          return scene_carrier_count() == 0 ? success() : check_table_geometry(pulse);
        if (uses_mesh()) return scene_carrier_count() == 0 ? success() : check_mesh_geometry(pulse);

        const auto* tx_times_s = static_cast<const double*>(pulse.tx.TxTime.data);
        const auto* tx_positions_m = static_cast<const double*>(pulse.tx.TxPos.data);
        const auto* rx_positions_m = static_cast<const double*>(pulse.windows.RcvPos.data);
        const double anchor_m[] = {reference_anchor_m_.x_m,
                                   reference_anchor_m_.y_m,
                                   reference_anchor_m_.z_m};

        for (int tx_row = 0; tx_row < pulse.header.tx_count; ++tx_row) {
          double elapsed_s = 0;
          status = target_time(pulse, tx_times_s[tx_row], elapsed_s);
          if (!is_ok(status)) return status;

          for (std::size_t index = 0; index < mesh_->target_count(); ++index) {
            const TargetState state = mesh_->target_state(index, elapsed_s, bodies_.data());
            const ScenePoint equivalent_m = target_equivalent_point(state);
            const double* velocity_m_s = state.velocity_m_s;
            const double position_m[3] = {equivalent_m.x_m, equivalent_m.y_m, equivalent_m.z_m};
            for (int j = 0; j < 3; ++j) {
              // The carrier stores the anchor-relative position and the
              // velocity in f32-range types.
              const double relative_m = position_m[j] - anchor_m[j];
              if (!std::isfinite(position_m[j]) || !std::isfinite(relative_m) ||
                  std::abs(relative_m) > std::numeric_limits<float>::max() ||
                  !std::isfinite(velocity_m_s[j]) ||
                  std::abs(velocity_m_s[j]) > std::numeric_limits<float>::max() ||
                  !std::isfinite(tx_positions_m[3 * tx_row + j]))
                return invalid("complex scene carrier position or velocity is not representable");
            }

            const double tx_range_squared = squared_range(position_m, tx_positions_m, tx_row);
            if (!std::isfinite(tx_range_squared) || tx_range_squared <= 0)
              return invalid("complex scene propagation legs must be positive and finite");
            for (int window = 0; window < pulse.header.window_count; ++window) {
              const double rx_range_squared = squared_range(position_m, rx_positions_m, window);
              if (!std::isfinite(rx_range_squared) || rx_range_squared <= 0)
                return invalid("complex scene propagation legs must be positive and finite");
            }
          }
        }
        return success();
      }

      // Evaluate each TX row's targets on the host and queue them in batches.
      // Point targets are single-bounce contributions, so each equivalent
      // point is the target position and entry_pos matches the point scatter
      // path exactly.
      Status write_rows(const PulseBlock& pulse,
                        const CarrierArrays& arrays,
                        cudaStream_t stream) const noexcept {
        const auto* tx_times_s = static_cast<const double*>(pulse.tx.TxTime.data);
        const std::size_t carrier_count = mesh_->target_count();

        for (int tx_row = 0; tx_row < pulse.header.tx_count; ++tx_row) {
          double elapsed_s = 0;
          Status status = target_time(pulse, tx_times_s[tx_row], elapsed_s);
          if (!is_ok(status)) return status;

          for (std::size_t first = 0; first < carrier_count; first += kEquivalentPointBatchSize) {
            EquivalentPointBatch point_batch{};
            point_batch.first = first;
            point_batch.size = std::min(kEquivalentPointBatchSize, carrier_count - first);
            for (std::size_t i = 0; i < point_batch.size; ++i) {
              const MeshTarget& target = mesh_->target(first + i);
              const TargetState state = mesh_->target_state(first + i, elapsed_s, bodies_.data());
              const ScenePoint equivalent_m = target_equivalent_point(state);

              EquivalentPointRow& row = point_batch.rows[i];
              row.position_m[0] = equivalent_m.x_m;
              row.position_m[1] = equivalent_m.y_m;
              row.position_m[2] = equivalent_m.z_m;
              for (int j = 0; j < 3; ++j) row.velocity_m_s[j] = state.velocity_m_s[j];
              row.rcs_sqm = target.rcs_sqm;
              row.coefficient_re = target.coefficient_re;
              row.coefficient_im = target.coefficient_im;
              row.instance_id = target.instance_id;
              row.bounce_order = 1;
            }
            status = write_equivalent_point_rows(arrays,
                                                 point_batch,
                                                 reference_anchor_m_,
                                                 tx_row,
                                                 carrier_count,
                                                 stream);
            if (!is_ok(status)) return status;
          }
        }
        return success();
      }

     public:
      // Throws ParamError on invalid params.
      Mechanism(const Params& params, SolverMethod method) : solver_(params, method) {}

      ModelInfo info() const noexcept override { return mechanism_info(solver_.method()); }

      // Bind the mesh (and for sbr the timeline and platform), check the
      // method against the mesh source, and split a mesh into its tiles: the
      // tiles fix the carrier count and the private memory.
      Status bind(const ModelBindings& bindings) noexcept override {
        if (mesh_ || prepared_) return invalid("complex scene mechanism is already bound");
        mesh_ = MeshModel::bound(bindings.at(kSceneSlot));
        if (!mesh_) return invalid("complex scene mechanism needs a complex_scene mesh model");
        try {
          bodies_.assign(mesh_->body_count(), BodyState{});
        } catch (const std::bad_alloc&) {
          return failure(StatusCode::out_of_memory, "complex scene body pose allocation failed");
        }
        if (solver_.method() == SolverMethod::sbr || uses_table()) {
          timeline_ = dynamic_cast<const ITimeline*>(bindings.at(kTimelineSlot));
          platform_ = dynamic_cast<const IKinematics*>(bindings.at(kPlatformSlot));
          if (!timeline_ || !platform_)
            return invalid("complex scene sbr and table need the timeline and platform models");
        }
        if (uses_table()) {
          waveform_ = dynamic_cast<const IWaveform*>(bindings.at(kWaveformSlot));
          if (!waveform_) return invalid("complex scene table needs the waveform model");
          if (mesh_->source() != SceneSource::table)
            return invalid("curf.complex_scene.table needs a mesh model with a table");
          return table_carriers_.plan(*mesh_, solver_.polarization());
        }
        if (solver_.method() == SolverMethod::points && mesh_->source() != SceneSource::targets)
          return invalid("curf.complex_scene.points needs targets, not a mesh");
        if (uses_mesh() && mesh_->source() != SceneSource::mesh)
          return invalid("curf.complex_scene.po and .sbr need a mesh, not targets or a table");
        return uses_mesh() ? mesh_carriers_.plan(*mesh_, solver_, MeshCarrierUse::alone)
                           : success();
      }

      // One sub-batch of N carriers per TX row: the target count (points) or
      // the tiles plus the diffuse points plus max_paths_per_row (po, sbr).
      Status capacity(MechanismCapacity& out) const noexcept override {
        if (!mesh_) return invalid("complex scene mechanism is not bound");
        const std::size_t carriers =
            uses_table() ? table_carriers_.carrier_count()
            : uses_mesh()
                ? mesh_carriers_.tile_count() + mesh_carriers_.diffuse_count() +
                      (solver_.method() == SolverMethod::sbr ? solver_.max_paths_per_row() : 0)
                : mesh_->target_count();
        if (carriers > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
          return unsupported("complex scene carrier count is not representable");
        out = {static_cast<std::int64_t>(carriers), 1};
        return success();
      }

      // The mesh's exact tracer size needs CUDA, so it is queried here, before
      // the planner reads the final allocation rows.
      Status discover(const RunContext& /*run*/) noexcept override {
        if (!mesh_ || prepared_) return invalid("complex scene mechanism discovery differs");
        return uses_mesh() ? mesh_carriers_.estimate_tracer(*mesh_) : success();
      }

      // Only the mesh's private allocations (none for points); no stage fields.
      Status planning_info(PlanningStageInfo& out) const noexcept override {
        PlanningStageInfo value{};
        if (uses_mesh()) {
          value.private_allocations = mesh_carriers_.allocations().data();
          value.private_count = mesh_carriers_.allocations().size();
        } else if (uses_table()) {
          value.private_allocations = table_carriers_.allocations().data();
          value.private_count = table_carriers_.allocations().size();
        }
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

      // Adopt the run's scene identity and the reference anchor that carrier
      // positions are relative to; build the tracer and device storage and,
      // for sbr, discover the candidates at the anchor transmissions. The
      // SBR path rows hold the selected block's TX rows. Host arithmetic needs
      // round-to-nearest.
      Status prepare(const RunContext& run) noexcept override {
        if (!mesh_ || prepared_) return invalid("complex scene mechanism setup differs");
        if (run.device != 0 || !run.scene || std::fegetround() != FE_TONEAREST)
          return invalid("complex scene needs a scene, device zero and round-to-nearest");
        const Status status = validate(*run.scene);
        if (!is_ok(status)) return status;
        if (!mesh_->prepared()) return invalid("complex scene mesh model is not prepared");

        const double* anchor_m = run.scene->frame.reference_anchor;
        for (int j = 0; j < 3; ++j)
          if (!std::isfinite(anchor_m[j]))
            return invalid("complex scene frame anchor is nonfinite");
        reference_anchor_m_ = {anchor_m[0], anchor_m[1], anchor_m[2]};
        if (uses_table()) {
          const Status table_status =
              table_carriers_.prepare(*mesh_, *timeline_, *platform_, *waveform_);
          if (!is_ok(table_status)) return table_status;
        }
        if (uses_mesh()) {
          std::vector<SbrGeometry> anchors;
          std::vector<std::int64_t> anchor_indices;
          double anchor_coverage_rad = 0.0;
          Status mesh_status = success();
          try {
            if (solver_.method() == SolverMethod::sbr)
              mesh_status = sbr_discovery_anchors(*timeline_,
                                                  *platform_,
                                                  *mesh_,
                                                  solver_.discovery_anchors(),
                                                  solver_.discovery_coverage_rad(),
                                                  anchors,
                                                  anchor_indices,
                                                  anchor_coverage_rad);
          } catch (const std::bad_alloc&) {
            return failure(StatusCode::out_of_memory, "complex scene SBR anchor allocation failed");
          }
          if (is_ok(mesh_status))
            mesh_status = mesh_carriers_.prepare(*mesh_,
                                                 solver_,
                                                 selected_transmissions_,
                                                 anchors,
                                                 anchor_coverage_rad);
          if (!is_ok(mesh_status)) return mesh_status;
          if (solver_.method() == SolverMethod::sbr)
            log_discovery(anchor_indices, anchor_coverage_rad);
        }
        scenario_id_ = run.scene->scenario_id;
        scene_version_ = run.scene->version;
        prepared_ = true;
        return success();
      }

      /**
       * A re-arm to the next collection. Method table follows it: apply selects its bin again
       * from the next collection's mid-collection look, as prepare does. The Session applies
       * the timeline's collection start before every other component's, and the platform's
       * knots and the waveform's parameters before that, so the timeline, platform and
       * waveform already describe the next collection. The carriers are sized for the largest
       * bin and the whole table is on the device, so nothing is allocated on the device (the
       * selection allocates host scratch). The carrier and the waveform's bandwidth are read
       * there too (they only warn), so new timeline or waveform parameters are followed.
       *
       * A look outside the table's coverage is refused by apply with invalid_argument, as
       * prepare refuses it: the Session latches it as the run fault, and the embedded
       * Simulator, which takes a refused re-arm as a reason to build the dwell's pipeline,
       * then gets prepare's refusal from that pipeline. The other methods build their tiles,
       * tracer and SBR paths for the collection they were prepared with and refuse in check.
       */
      Status check_collection_start(const CollectionStart& /*start*/) const noexcept override {
        if (uses_table()) return success();
        return {StatusCode::not_supported,
                "complex scene po, sbr and points mechanisms are built for the collection they "
                "were prepared with; a next collection needs a new run"};
      }
      Status apply_collection_start(const CollectionStart& /*start*/) noexcept override {
        if (!uses_table()) return success();
        if (!prepared_) return invalid("complex scene mechanism is not prepared");
        return table_carriers_.restart(*mesh_, *timeline_, *platform_, *waveform_);
      }

      // Only checks the scene identity; the collection work happened at prepare (and, for a
      // table on a re-armed pipeline, at the collection start).
      Status prepare_collection(const SceneSnapshot& scene,
                                const CollectionLookahead& /*lookahead*/,
                                const ExecCtx& /*ctx*/) noexcept override {
        if (!prepared_ || scene.scenario_id != scenario_id_ || scene.version != scene_version_)
          return invalid("complex scene collection scene differs");
        return success();
      }

      // Check the block, its geometry and the work limits; then reserve one
      // sub-batch, fill it on ctx.stream and submit it.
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

        // The point path checks PD look-back coverage in synthesis; these
        // carriers have no look-back support yet. A table's carriers are per-TX points like
        // the point path's, so synthesis's look-back check covers them too.
        if (!uses_table() && has_receive_history(pulse))
          return unsupported("complex scene does not support receive history yet");
        if (uses_table()) {
          if (pulse.header.tx_count > TableCarrierScene::kMaximumRows)
            return failure(StatusCode::work_limit,
                           "complex scene table block has more TX rows than its planned rows hold");
          status = table_carriers_.compute_poses(*mesh_, pulse);
          if (!is_ok(status)) return status;
        }

        if (uses_mesh()) {
          if (pulse.header.tx_count > mesh_carriers_.row_capacity())
            return failure(StatusCode::work_limit,
                           "complex scene mesh block has more TX rows than its planned rows hold");
          status = mesh_carriers_.compute_poses(*mesh_, pulse);
          if (is_ok(status)) status = mesh_carriers_.compute_paths(pulse.header.tx_count);
          if (!is_ok(status)) return status;
        }
        status = check_geometry(pulse);
        if (!is_ok(status)) return status;

        // The points method counts, as the point path does, one carrier and one
        // path per [TX, target] row; a mesh or table counts N carriers (tiles and SBR path
        // slots, or the table's columns) and N * T paths. Both store f64 positions and c64
        // amplitudes per row.
        const std::int64_t tx_count = pulse.header.tx_count;
        const auto carrier_count = static_cast<std::int64_t>(scene_carrier_count());
        if (ctx.limits) {
          const std::int64_t total = carrier_count * tx_count;
          status = check_work_limits(
              *ctx.limits,
              uses_mesh() || uses_table() ? carrier_count : total,
              total,
              total * static_cast<std::int64_t>(sizeof(double) * 3 + sizeof(c64)));
          if (!is_ok(status)) return status;
        }

        // One per_tx scalar sub-batch with velocity and labels, nothing
        // applied, no frequency dependence.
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
          status = uses_table()  ? table_carriers_.write(reservation.arrays,
                                                        static_cast<std::size_t>(tx_count),
                                                        reference_anchor_m_,
                                                        ctx.stream)
                   : uses_mesh() ? mesh_carriers_.write(reservation.arrays,
                                                        static_cast<std::size_t>(tx_count),
                                                        reference_anchor_m_,
                                                        ctx.stream)
                                 : write_rows(pulse, reservation.arrays, ctx.stream);
        if (!is_ok(status)) {
          const Status cancel = sink.cancel(reservation.token, ctx);
          return is_ok(cancel) ? status : cancel;
        }
        return sink.submit(header, reservation.token, ctx);
      }
    };

    template <SolverMethod Method>
    Status create(void* /*state*/, const Params& params, IModel*& out) noexcept {
      if constexpr (!kSolversBuilt && Method != SolverMethod::table)
        return unsupported(solvers_unavailable(type_name(Method)));
      return create_model<Mechanism>(out, params, Method);
    }

    template <SolverMethod Method>
    Status add(Registry& registry, const ParamSchema& schema) noexcept {
      const bool sbr = Method == SolverMethod::sbr;
      const bool table = Method == SolverMethod::table;
      return registry.add_model({mechanism_info(Method),
                                 &schema,
                                 {nullptr, &create<Method>, delete_model},
                                 {},
                                 table ? kTableSlots
                                 : sbr ? kSbrSlots
                                       : kMeshSlots,
                                 table ? 4
                                 : sbr ? 3
                                       : 1});
    }
  }  // namespace

  Status register_mechanisms(Registry& registry) noexcept {
    Status status = add<SolverMethod::points>(registry, points_schema());
    if (is_ok(status)) status = add<SolverMethod::po>(registry, po_schema());
    if (is_ok(status)) status = add<SolverMethod::sbr>(registry, sbr_schema());
    if (is_ok(status)) status = add<SolverMethod::table>(registry, table_schema());
    return status;
  }
}  // namespace curf::complex_scene
