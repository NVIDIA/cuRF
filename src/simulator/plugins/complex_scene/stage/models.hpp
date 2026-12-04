// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The complex-scene mesh model and the solver settings of its mechanisms.
 *
 * The mesh model holds the scene geometry, a point list or a posed triangle
 * mesh. It is immutable after construction and uses a plugin-private interface
 * name, so only this plugin's scattering mechanisms (stage/mechanism.hpp) bind
 * it. SolverSettings are a mechanism's own params: how it turns the mesh into
 * carriers.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <curf/simulator/runtime/stage_io.hpp>
#include <memory>
#include <string>
#include <vector>

#include "carriers/equivalent_points.hpp"
#include "mesh/materials.hpp"
#include "mesh/mesh.hpp"
#include "po/triangle_po.hpp"
#include "sbr/anchor_coverage.hpp"
#include "sbr/sbr.hpp"
#include "stage/table_source.hpp"

namespace curf::complex_scene {
  inline constexpr const char* kMeshInterface = "IComplexSceneMesh";

  // One Swerling 0 point target with a complex field coefficient: position_m (at the
  // model epoch) and velocity_m_s are in the scene frame, or in the body frame of bound
  // kinematics model `body` (its index in the kinematics slot; -1 for the scene frame),
  // from its kinematics_entity.
  struct MeshTarget {
    std::int64_t instance_id;
    double position_m[3];
    double velocity_m_s[3];
    double rcs_sqm;
    double coefficient_re, coefficient_im;
    std::uint64_t kinematics_entity;  // 0: the scene frame
    std::int32_t body;
  };

  // A bound body's pose at one time: position (m), velocity (m/s), body-to-scene
  // rotation and scene-frame angular velocity (rad/s).
  struct BodyState {
    double position_m[3], velocity_m_s[3], rotation[3][3], angular_velocity[3];
  };

  // A target's scene position (m) and velocity (m/s) at one time.
  struct TargetState {
    double position_m[3], velocity_m_s[3];
  };

  // The scene geometry a mesh model holds: a point-target list, a triangle mesh, or a
  // scattering-center table (stage/table_source.hpp) in the mesh frame.
  enum class SceneSource : std::uint8_t { targets, mesh, table };

  enum class ProceduralShape : std::uint8_t { plate, box, dihedral, trihedral, sphere };

  // Host scratch for MeshModel::row_poses: the kinematics outputs of up to `rows` times.
  struct PoseScratch {
    explicit PoseScratch(std::size_t rows = 0)
        : positions_m(3 * rows),
          velocities_m_s(3 * rows),
          attitudes(4 * rows),
          angular_velocities(3 * rows) {}
    std::vector<double> positions_m, velocities_m_s, attitudes, angular_velocities;
  };

  // Besides this plugin's mechanisms, a mesh source serves other plugins through the
  // contract mixin IRigidMesh (sea clutter's hulls).
  // A mesh keeps nothing per collection: its kinematics are queried at absolute epochs, and the
  // mechanisms that read it derive their collection state themselves. So it follows a re-arm
  // (CollectionIndependent), and with no timeline or waveform value of its own it follows
  // parameter replacement in other models (IParamUpdateModel); whether a re-arm runs is the
  // mechanisms' decision.
  class MeshModel final : public IModel,
                          public IModelBinder,
                          public IRigidMesh,
                          public CollectionIndependent,
                          public IParamUpdateModel {
   public:
    // A mesh binds exactly one kinematics model, its body motion; a target list binds
    // any number, which its targets name by entity_id.
    static constexpr ModelSlotInfo kSlots[] = {{"kinematics", "IKinematics", 1, 0, 0, true, true}};

    // Throws ParamError on an invalid configuration. A mesh source is loaded here:
    // the OBJ file or procedural shape, the material table and the optional
    // material map. Relative paths resolve against the process working directory
    // (the repository root for curf-run). A missing or malformed file is an
    // invalid configuration.
    explicit MeshModel(const Params& params);

    // The mesh model behind a binding of this plugin's kMeshInterface slot;
    // null for any other model.
    static const MeshModel* bound(const IModel* model) noexcept {
      return dynamic_cast<const MeshModel*>(model);
    }

    ModelInfo info() const noexcept override;
    Status bind(const ModelBindings& bindings) noexcept override;
    Status prepare(const RunContext& run) noexcept override;

    bool prepared() const noexcept { return prepared_; }
    SceneSource source() const noexcept { return source_; }
    // Table source only: the loaded table, shared with every model that names the same file.
    const std::shared_ptr<const LoadedTable>& table() const noexcept { return table_; }
    // Mesh and table sources: the bound body motion; null before bind.
    const IKinematics* kinematics() const noexcept { return kinematics_; }
    // Mesh only: edges used by exactly one triangle, counted at construction.
    std::size_t open_edges() const noexcept { return open_edges_; }

    // IRigidMesh (empty for a target list).
    std::int64_t mesh_vertex_count() const noexcept override;
    const double* mesh_vertices_m() const noexcept override;
    std::int64_t mesh_triangle_count() const noexcept override;
    const std::uint32_t* mesh_triangles() const noexcept override;
    std::int64_t mesh_open_edge_count() const noexcept override;
    std::int64_t mesh_label() const noexcept override { return mesh_id_; }
    const IKinematics* mesh_kinematics() const noexcept override { return kinematics_; }
    Status mesh_poses(Epoch epoch,
                      const double* times_s,
                      std::int64_t count,
                      RigidPose* out) const noexcept override;

    std::size_t target_count() const noexcept { return targets_.size(); }
    const MeshTarget& target(std::size_t index) const noexcept { return targets_[index]; }
    // Target list only: the bound kinematics models, and each one's pose at block_epoch
    // + offset_s into out[0 .. body_count()).
    std::size_t body_count() const noexcept { return bodies_.size(); }
    Status body_states(Epoch block_epoch, double offset_s, BodyState* out) const noexcept;
    // A target's scene state at elapsed_s after the model epoch: x = position + elapsed_s *
    // velocity in its frame; on a body, p + R x and v + w x (R x) + R velocity.
    TargetState target_state(std::size_t index,
                             double elapsed_s,
                             const BodyState* bodies) const noexcept;

    // Mesh source only: the mesh in its own frame, without omitted faces, and one
    // material per mesh material id.
    const TriangleMesh& mesh() const noexcept { return mesh_; }
    const std::vector<Material>& materials() const noexcept { return materials_; }
    std::int64_t mesh_id() const noexcept { return mesh_id_; }
    // The model epoch: the time origin of the target list, and the reference of the
    // mesh's discovery queries.
    Epoch epoch() const noexcept { return epoch_; }

    // Mesh source only: the rigid pose of the mesh at each of `count` times (seconds
    // after `epoch`) from the bound kinematics and the body transform. Fills every
    // MeshRowPose field except radar_local_m and carrier_hz; scratch holds >= count rows.
    Status row_poses(Epoch epoch,
                     const double* times_s,
                     std::size_t count,
                     MeshRowPose* out,
                     PoseScratch& scratch) const noexcept;

    // Seconds from the model epoch to block_epoch + offset_s, computed as
    // curf.simulation.scene.points does: integer nanoseconds first, then the offset.
    Status elapsed_seconds(Epoch block_epoch, double offset_s, double& elapsed_s) const noexcept;

   private:
    // The configured mesh source; loaded by the constructor.
    struct MeshSourceConfig {
      std::string obj_path;    // empty for a procedural shape or a table
      std::string table_path;  // a scattering-center table instead of a mesh
      ProceduralShape shape = ProceduralShape::plate;
      double sizes_m[3] = {0, 0, 0};  // the shape's lengths, in procedural.hpp argument order
      int count = 0;                  // subdivisions, or the sphere refinement
      std::string materials_path;     // empty: every face is PEC
      std::string material_map_path;  // empty: labels name catalog materials
      double material_frequency_hz = 0;
    };

    void read_mesh_source(const Params& source);
    void read_procedural(const Params& procedural);
    void read_body(const Params* body);
    Status load_mesh() noexcept;
    Status load_mesh_materials() noexcept;
    void remove_omitted_faces(const std::vector<bool>& omitted);

    Epoch epoch_{};
    SceneSource source_ = SceneSource::targets;
    std::vector<MeshTarget> targets_;
    MeshSourceConfig mesh_source_;
    // The static mesh-to-body transform: the body origin (rotation center) in mesh
    // coordinates and the mesh-to-body rotation.
    double rotation_center_m_[3] = {0, 0, 0};
    double body_rotation_[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    const IKinematics* kinematics_ = nullptr;
    std::vector<const IKinematics*> bodies_;  // target list: the bound kinematics models
    std::int64_t mesh_id_ = 0;
    TriangleMesh mesh_;
    std::size_t open_edges_ = 0;
    std::vector<Material> materials_;
    std::shared_ptr<const LoadedTable> table_;
    bool prepared_ = false;
    bool bound_ = false;
  };

  // points: a target list; po and sbr: a triangle mesh; table: a scattering-center table.
  enum class SolverMethod : std::uint8_t { points, po, sbr, table };

  // The most SBR path carriers per TX row; with the tiles, a row stays within the
  // int32 carrier count.
  inline constexpr std::int64_t kMaximumPathsPerRow = std::int64_t{1} << 24;
  // A surface-bound scene_sbr's defaults for the controls its params leave unset.
  inline constexpr std::size_t kSurfacePathsPerRow = std::size_t{1} << 23;
  inline constexpr std::size_t kSurfaceLaunchNodes = std::size_t{1} << 21;
  inline constexpr int kSurfaceRefinementLevels = 2;
  inline constexpr int kSurfaceFacetSeedRays = 1;

  // Bounds and default of max_chunk_entries, the [TX row, tile] entries per device chunk.
  inline constexpr std::int64_t kMinimumChunkEntries = 256;
  inline constexpr std::int64_t kMaximumChunkEntries = std::int64_t{1} << 24;
  inline constexpr std::size_t kDefaultChunkEntries = std::size_t{1} << 20;

  // The diffuse block, methods po and sbr: when enabled, each tile of a material
  // with S > 0 carries seeded diffuse point carriers at density_per_m2, and S reduces the
  // specular amplitudes. Disabled, the materials' diffuse parameters are ignored and every
  // result equals the mechanism's without the block.
  struct DiffuseControls {
    bool enabled = false;
    double density_per_m2 = 16.0;
    std::uint64_t seed = 1;
  };

  // A mechanism's solver controls; the method is fixed by the mechanism type.
  class SolverSettings {
   public:
    // Throws ParamError on an invalid configuration.
    SolverSettings(const Params& params, SolverMethod method);

    SolverMethod method() const noexcept { return method_; }
    // The PO controls, used by po and sbr; max_tile_m is set (finite, > 0) for both. Method
    // table reads the polarization only.
    Polarization polarization() const noexcept { return polarization_; }
    double max_tile_m() const noexcept { return max_tile_m_; }
    bool shadowing() const noexcept { return shadowing_; }
    // The diffuse controls, methods po and sbr.
    const DiffuseControls& diffuse() const noexcept { return diffuse_; }

    // The SBR controls, method sbr only; the polarization is the PO one.
    const SbrDiscoveryControls& discovery_controls() const noexcept { return discovery_; }
    // Discovery anchors: a count (>= 2; at or above the collection's transmission count,
    // every transmission), or 0 to place them by discovery_coverage_rad.
    std::int64_t discovery_anchors() const noexcept { return discovery_anchors_; }
    double discovery_coverage_rad() const noexcept { return discovery_coverage_rad_; }
    const SbrEvaluationControls& evaluation_controls() const noexcept { return evaluation_; }
    // 0 when the params leave it unset (scene_sbr's schema allows that; sbr's requires it).
    std::size_t max_paths_per_row() const noexcept { return max_paths_per_row_; }
    // scene_sbr with a surface: max_paths_per_row 2^23, launch_nodes 2^21, refinement_levels
    // 2, one facet seed ray and receiver launches, each only where the params leave it unset.
    void use_surface_defaults() noexcept;
    // Methods po and sbr: [TX row, tile] entries per device chunk, a power of two.
    std::size_t max_chunk_entries() const noexcept { return max_chunk_entries_; }

   private:
    void read_sbr_controls(const Params& params);
    void read_diffuse(const Params& diffuse);
    void read_discovery(const Params& discovery);

    SolverMethod method_ = SolverMethod::points;
    Polarization polarization_ = Polarization::hh;
    double max_tile_m_ = 0;
    bool shadowing_ = true;
    DiffuseControls diffuse_{};
    SbrDiscoveryControls discovery_{};
    std::int64_t discovery_anchors_ = 0;
    double discovery_coverage_rad_ = kDefaultAnchorCoverageRad;
    SbrEvaluationControls evaluation_{};
    std::size_t max_paths_per_row_ = 0;
    std::size_t max_chunk_entries_ = kDefaultChunkEntries;
    // Which discovery controls the params set.
    bool launch_nodes_set_ = false, refinement_set_ = false, facet_seeds_set_ = false,
         receiver_set_ = false;
  };

  // curf.complex_scene.mesh.
  Status register_mesh_model(Registry& registry) noexcept;
}  // namespace curf::complex_scene
