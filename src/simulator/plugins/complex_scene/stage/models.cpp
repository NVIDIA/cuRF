// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Construction, preparation and registration of the complex-scene models.
 *
 * Configurations arrive already validated against the schemas; the
 * constructors check values and copy them, so no YAML storage is borrowed
 * after construction. A mesh is read from disk or generated in the constructor.
 * Models do no CUDA work.
 */
#include "stage/models.hpp"

#include <array>
#include <cmath>
#include <curf/core/diagnostics.hpp>
#include <curf_internal/epoch.hpp>
#include <initializer_list>
#include <limits>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "mesh/procedural.hpp"
#include "stage/schemas.hpp"
#include "stage/stage_support.hpp"

namespace curf::complex_scene {
  namespace {
    // How far (m, per axis) body.rotation_center_m may lie from the rotation center
    // that IRotationCenter kinematics declare.
    constexpr double kRotationCenterTolerance_m = 1e-9;

    // Decode a schema-checked [x, y, z]; an absent field is zero.
    void vector3_or_zero(const Params* value, double (&out)[3]) {
      out[0] = out[1] = out[2] = 0;
      if (!value) return;
      const std::array<double, 3> components = vector3(*value);
      for (std::size_t i = 0; i < 3; ++i) out[i] = components[i];
    }

    // Decode one target with the defaults of curf.simulation.scene.points: zero
    // velocity, unit coefficient and the list index as ID.
    MeshTarget mesh_target(const Params& row, std::size_t list_index) {
      MeshTarget target{};
      const Params* position = find(row, "position_m");
      require(position != nullptr, "complex scene target needs position_m");
      vector3_or_zero(position, target.position_m);
      vector3_or_zero(find(row, "velocity_m_s"), target.velocity_m_s);
      target.kinematics_entity = 0;
      target.body = -1;
      if (const Params* entity = find(row, "kinematics_entity")) {
        require(entity->kind == ParamKind::integer && entity->value.integer > 0,
                "complex scene target kinematics_entity must be a positive integer");
        target.kinematics_entity = static_cast<std::uint64_t>(entity->value.integer);
      }

      const Params* rcs = find(row, "rcs_sqm");
      require(rcs != nullptr, "complex scene target needs rcs_sqm");
      target.rcs_sqm = number(*rcs);
      require(target.rcs_sqm >= 0, "complex scene target rcs_sqm must be nonnegative");

      target.coefficient_re = 1;
      target.coefficient_im = 0;
      if (const Params* coefficient = find(row, "coefficient")) {
        require(coefficient->kind == ParamKind::list && coefficient->value.list.size == 2,
                "complex scene coefficient must be [real, imaginary]");
        target.coefficient_re = number(coefficient->value.list.data[0]);
        target.coefficient_im = number(coefficient->value.list.data[1]);
      }

      require(list_index <= static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()),
              "complex scene target count overflows");
      target.instance_id = static_cast<std::int64_t>(list_index);
      if (const Params* id = find(row, "id")) {
        require(id->kind == ParamKind::integer && id->value.integer >= 0,
                "complex scene target id must be a nonnegative integer");
        target.instance_id = id->value.integer;
      }
      if (const Params* fluctuation = find(row, "fluctuation_model"))
        require(fluctuation->kind == ParamKind::string &&
                    equal(fluctuation->value.string, "swerling_0"),
                "complex scene targets support only swerling_0");
      return target;
    }

    std::string text_value(const Params& value, const char* message) {
      require(value.kind == ParamKind::string, message);
      return {value.value.string.data, value.value.string.size};
    }

    // A required length (m), finite and > 0.
    double positive_length(const Params& object, std::string_view key) {
      const Params* value = find_present(object, key);
      require(value != nullptr, "complex scene procedural mesh is missing a size");
      const double length_m = number(*value);
      require(length_m > 0, "complex scene procedural mesh sizes must be > 0");
      return length_m;
    }

    // Subdivisions (1 to kMaxSubdivisions) or the sphere refinement (0 to
    // kMaxSphereRefinement). The cap keeps a flat face at 2 * 4096^2 triangles.
    constexpr std::int64_t kMaxSubdivisions = 4096;

    int bounded_count(const Params& object,
                      std::string_view key,
                      std::int64_t minimum,
                      std::int64_t maximum) {
      const Params* value = find_present(object, key);
      require(value != nullptr && value->kind == ParamKind::integer,
              "complex scene procedural mesh needs an integer subdivisions or refinement");
      require(value->value.integer >= minimum && value->value.integer <= maximum,
              "complex scene procedural mesh subdivisions or refinement is out of range");
      return static_cast<int>(value->value.integer);
    }

    // The rotation (mesh frame to scene frame) of a scalar-first quaternion
    // [w, x, y, z], identity when absent. The norm must be within 1e-9 of 1; the
    // quaternion is normalized before use.
    // The rotation matrix of a quaternion [w, x, y, z] divided by `length`, its norm:
    // the active rotation v -> q v q*.
    void quaternion_rotation(const double (&quaternion)[4],
                             double length,
                             double (&rotation)[3][3]) noexcept {
      const double w = quaternion[0] / length;
      const double x = quaternion[1] / length;
      const double y = quaternion[2] / length;
      const double z = quaternion[3] / length;
      rotation[0][0] = 1 - 2 * (y * y + z * z);
      rotation[0][1] = 2 * (x * y - w * z);
      rotation[0][2] = 2 * (x * z + w * y);
      rotation[1][0] = 2 * (x * y + w * z);
      rotation[1][1] = 1 - 2 * (x * x + z * z);
      rotation[1][2] = 2 * (y * z - w * x);
      rotation[2][0] = 2 * (x * z - w * y);
      rotation[2][1] = 2 * (y * z + w * x);
      rotation[2][2] = 1 - 2 * (x * x + y * y);
    }

    double quaternion_length(const double (&quaternion)[4]) noexcept {
      return std::sqrt(quaternion[0] * quaternion[0] + quaternion[1] * quaternion[1] +
                       quaternion[2] * quaternion[2] + quaternion[3] * quaternion[3]);
    }

    // A configured unit quaternion (identity when absent) as a rotation matrix.
    void attitude_rotation(const Params* attitude, double (&rotation)[3][3]) {
      double quaternion[4] = {1, 0, 0, 0};
      if (attitude) {
        require(attitude->kind == ParamKind::list && attitude->value.list.size == 4,
                "complex scene body attitude must be [w, x, y, z]");
        for (std::size_t i = 0; i < 4; ++i) quaternion[i] = number(attitude->value.list.data[i]);
      }
      const double length = quaternion_length(quaternion);
      require(std::abs(length - 1.0) <= 1e-3,
              "complex scene body attitude quaternion norm must be within 1e-3 of 1");
      quaternion_rotation(quaternion, length, rotation);
    }

    // A file error from a loader becomes invalid_argument: an io_error with the
    // given message, anything else with the loader's own message.
    Status file_status(Status status, const char* unreadable_message) {
      if (is_ok(status)) return status;
      if (status.code == StatusCode::io_error) return invalid(unreadable_message);
      if (status.code == StatusCode::out_of_memory) return status;
      return invalid(status.message);
    }

    // Both models are immutable after construction.
    Status prepare_once(bool& prepared) noexcept {
      if (prepared) return invalid("complex scene model is already prepared");
      prepared = true;
      return success();
    }

    constexpr ModelInfo kMeshInfo{"curf.complex_scene.mesh",
                                  kMeshInterface,
                                  1,
                                  0,
                                  0,
                                  ReusePolicy::immutable_model};
  }  // namespace

  MeshModel::MeshModel(const Params& params) {
    if (const Params* epoch = find(params, "epoch_gps_ns")) {
      require(epoch->kind == ParamKind::integer, "complex scene epoch_gps_ns must be an integer");
      epoch_.gps_ns = epoch->value.integer;
    }

    const Params* targets = find_present(params, "targets");
    const Params* mesh = find_present(params, "mesh");
    const Params* body = find_present(params, "body");
    require((targets != nullptr) != (mesh != nullptr),
            "complex scene mesh needs exactly one of targets or mesh");
    if (mesh) {
      source_ = SceneSource::mesh;
      read_mesh_source(*mesh);
      read_body(body);
      if (!mesh_source_.table_path.empty()) {
        // A table replaces the geometry: no OBJ, no materials, no tiles.
        source_ = SceneSource::table;
        std::string reason;
        try {
          table_ = load_scatterer_table(mesh_source_.table_path, reason);
        } catch (const std::bad_alloc&) {
          throw failure(StatusCode::out_of_memory, "complex scene mesh table allocation failed");
        }
        if (!table_) {
          log(LogLevel::error, "complex scene mesh table: " + reason);
          throw ParamError{"complex scene mesh table cannot be read (the log gives the reason)"};
        }
        return;
      }
      // Loaded now, not at prepare, so the mechanism can size its storage for the
      // runtime planner before any model or stage is prepared.
      const Status status = load_mesh();
      if (status.code == StatusCode::out_of_memory) throw status;
      if (!is_ok(status)) throw ParamError{status.message};
      open_edges_ = open_edge_count(mesh_);
      return;
    }

    require(body == nullptr, "complex scene body applies only to a mesh");
    require(targets->kind == ParamKind::list, "complex scene mesh needs a targets list");
    const ParamList& rows = targets->value.list;
    require(rows.size <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()),
            "complex scene target count is not representable by the carrier header");
    targets_.reserve(rows.size);
    for (std::size_t i = 0; i < rows.size; ++i) targets_.push_back(mesh_target(rows.data[i], i));
  }

  void MeshModel::read_mesh_source(const Params& source) {
    require(source.kind == ParamKind::object, "complex scene mesh must be an object");
    const Params* obj = find_present(source, "obj");
    const Params* procedural = find_present(source, "procedural");
    const Params* table = find_present(source, "table");
    require(int{obj != nullptr} + int{procedural != nullptr} + int{table != nullptr} == 1,
            "complex scene mesh needs exactly one of obj, procedural or table");
    if (table) {
      mesh_source_.table_path = text_value(*table, "complex scene mesh table must be a path");
      require(!mesh_source_.table_path.empty(), "complex scene mesh table path is empty");
      for (const char* key : {"materials", "material_map", "material_frequency_hz"})
        require(find_present(source, key) == nullptr,
                "complex scene mesh table takes no materials, material_map or "
                "material_frequency_hz: the table holds the scattering");
    } else if (obj) {
      mesh_source_.obj_path = text_value(*obj, "complex scene mesh obj must be a path");
      require(!mesh_source_.obj_path.empty(), "complex scene mesh obj path is empty");
    } else {
      read_procedural(*procedural);
    }

    if (const Params* materials = find_present(source, "materials")) {
      mesh_source_.materials_path =
          text_value(*materials, "complex scene mesh materials must be a path");
      require(!mesh_source_.materials_path.empty(), "complex scene mesh materials path is empty");
      require(find_present(source, "material_frequency_hz") != nullptr,
              "complex scene mesh materials need material_frequency_hz");
    }
    if (const Params* map = find_present(source, "material_map")) {
      require(!mesh_source_.materials_path.empty(),
              "complex scene mesh material_map needs materials");
      mesh_source_.material_map_path =
          text_value(*map, "complex scene mesh material_map must be a path");
      require(!mesh_source_.material_map_path.empty(),
              "complex scene mesh material_map path is empty");
    }
    if (const Params* frequency = find_present(source, "material_frequency_hz")) {
      require(!mesh_source_.materials_path.empty(),
              "complex scene mesh material_frequency_hz is only used with materials");
      mesh_source_.material_frequency_hz = number(*frequency);
      require(mesh_source_.material_frequency_hz > 0,
              "complex scene mesh material_frequency_hz must be > 0");
    }

    if (const Params* id = find_present(source, "id")) {
      require(id->kind == ParamKind::integer && id->value.integer >= 0,
              "complex scene mesh id must be a nonnegative integer");
      mesh_id_ = id->value.integer;
    }
  }

  void MeshModel::read_procedural(const Params& procedural) {
    require(procedural.kind == ParamKind::object,
            "complex scene procedural mesh must be an object");
    const Params* shape = find_present(procedural, "shape");
    require(shape != nullptr, "complex scene procedural mesh needs a shape");
    const std::string name = text_value(*shape, "complex scene procedural shape must be text");
    MeshSourceConfig& config = mesh_source_;
    if (name == "plate") {
      config.shape = ProceduralShape::plate;
      config.sizes_m[0] = positive_length(procedural, "width_m");
      config.sizes_m[1] = positive_length(procedural, "height_m");
      config.count = bounded_count(procedural, "subdivisions", 1, kMaxSubdivisions);
    } else if (name == "box") {
      config.shape = ProceduralShape::box;
      config.sizes_m[0] = positive_length(procedural, "size_x_m");
      config.sizes_m[1] = positive_length(procedural, "size_y_m");
      config.sizes_m[2] = positive_length(procedural, "size_z_m");
    } else if (name == "dihedral") {
      config.shape = ProceduralShape::dihedral;
      config.sizes_m[0] = positive_length(procedural, "fold_length_m");
      config.sizes_m[1] = positive_length(procedural, "plate_width_m");
      config.count = bounded_count(procedural, "subdivisions", 1, kMaxSubdivisions);
    } else if (name == "trihedral") {
      config.shape = ProceduralShape::trihedral;
      config.sizes_m[0] = positive_length(procedural, "edge_m");
      config.count = bounded_count(procedural, "subdivisions", 1, kMaxSubdivisions);
    } else if (name == "sphere") {
      config.shape = ProceduralShape::sphere;
      config.sizes_m[0] = positive_length(procedural, "radius_m");
      config.count = bounded_count(procedural, "refinement", 0, kMaxSphereRefinement);
    } else {
      throw ParamError{
          "complex scene procedural shape must be plate, box, dihedral, trihedral or sphere"};
    }
  }

  void MeshModel::read_body(const Params* body) {
    if (!body) return;
    require(body->kind == ParamKind::object, "complex scene body must be an object");
    vector3_or_zero(find_present(*body, "rotation_center_m"), rotation_center_m_);
    attitude_rotation(find_present(*body, "attitude"), body_rotation_);
  }

  ModelInfo MeshModel::info() const noexcept { return kMeshInfo; }

  Status MeshModel::bind(const ModelBindings& bindings) noexcept {
    if (prepared_ || bound_) return invalid("complex scene mesh is already bound");
    bound_ = true;
    const std::size_t count = bindings.size(0);
    if (source_ == SceneSource::targets) {
      try {
        for (std::size_t k = 0; k < count; ++k) {
          const auto* body = dynamic_cast<const IKinematics*>(bindings.at(0, k));
          if (!body) return invalid("complex scene target kinematics is not an IKinematics");
          for (const IKinematics* other : bodies_)
            if (other->entity_id() == body->entity_id())
              return invalid("complex scene target kinematics share an entity_id");
          bodies_.push_back(body);
        }
      } catch (const std::bad_alloc&) {
        return failure(StatusCode::out_of_memory, "complex scene binding allocation failed");
      }
      for (MeshTarget& target : targets_) {
        if (target.kinematics_entity == 0) continue;
        for (std::size_t k = 0; k < bodies_.size(); ++k)
          if (bodies_[k]->entity_id() == target.kinematics_entity)
            target.body = static_cast<std::int32_t>(k);
        if (target.body < 0)
          return invalid("complex scene target kinematics_entity matches no bound model");
      }
      return success();
    }
    if (count != 1) return invalid("complex scene mesh needs exactly one kinematics binding");
    kinematics_ = dynamic_cast<const IKinematics*>(bindings.at(0));
    if (!kinematics_) return invalid("complex scene mesh kinematics is not an IKinematics");
    // Kinematics that pose a body about a fixed point (seakeeping: the center of gravity)
    // need the mesh to rotate about that same point.
    if (const auto* center = dynamic_cast<const IRotationCenter*>(kinematics_)) {
      const std::array<double, 3> center_m = center->rotation_center_m();
      for (int axis = 0; axis < 3; ++axis)
        if (!(std::abs(rotation_center_m_[axis] - center_m[axis]) <= kRotationCenterTolerance_m))
          return invalid(
              "complex scene body.rotation_center_m must equal the center of gravity of its "
              "seakeeping kinematics");
    }
    return success();
  }

  Status MeshModel::prepare(const RunContext& /*run*/) noexcept {
    if (source_ != SceneSource::targets && !kinematics_)
      return invalid("complex scene mesh needs exactly one kinematics binding");
    for (const MeshTarget& target : targets_)
      if (target.kinematics_entity != 0 && target.body < 0)
        return invalid("complex scene target kinematics_entity matches no bound model");
    return prepare_once(prepared_);
  }

  Status MeshModel::body_states(Epoch block_epoch, double offset_s, BodyState* out) const noexcept {
    for (std::size_t k = 0; k < bodies_.size(); ++k) {
      double time[1] = {offset_s}, position[3], velocity[3], attitude[4], rate[3];
      const auto view = [](double* data, std::uint8_t rank, std::int64_t width) {
        TensorView result{data, DType::f64, Device::host, rank, 0, -1, {1}};
        if (rank == 2) result.shape[1] = width;
        return result;
      };
      const Status status = bodies_[k]->pose(block_epoch,
                                             view(time, 1, 1),
                                             view(position, 2, 3),
                                             view(velocity, 2, 3),
                                             view(attitude, 2, 4),
                                             view(rate, 2, 3));
      if (!is_ok(status)) return status;
      const double quaternion[4] = {attitude[0], attitude[1], attitude[2], attitude[3]};
      const double length = quaternion_length(quaternion);
      if (!std::isfinite(length) || !(length > 0))
        return invalid("complex scene kinematics attitude is not a finite quaternion");
      BodyState& state = out[k];
      quaternion_rotation(quaternion, length, state.rotation);
      for (int j = 0; j < 3; ++j) {
        state.position_m[j] = position[j];
        state.velocity_m_s[j] = velocity[j];
        state.angular_velocity[j] = rate[j];
      }
    }
    return success();
  }

  TargetState MeshModel::target_state(std::size_t index,
                                      double elapsed_s,
                                      const BodyState* bodies) const noexcept {
    const MeshTarget& target = targets_[index];
    TargetState state{};
    for (int j = 0; j < 3; ++j) {
      double coordinate_m = target.position_m[j];
      coordinate_m += elapsed_s * target.velocity_m_s[j];
      state.position_m[j] = coordinate_m;
      state.velocity_m_s[j] = target.velocity_m_s[j];
    }
    if (target.body < 0) return state;
    const BodyState& body = bodies[target.body];
    double lever_m[3], carried_m_s[3];
    for (int i = 0; i < 3; ++i) {
      lever_m[i] = body.rotation[i][0] * state.position_m[0] +
                   body.rotation[i][1] * state.position_m[1] +
                   body.rotation[i][2] * state.position_m[2];
      carried_m_s[i] = body.rotation[i][0] * state.velocity_m_s[0] +
                       body.rotation[i][1] * state.velocity_m_s[1] +
                       body.rotation[i][2] * state.velocity_m_s[2];
    }
    const double* w = body.angular_velocity;
    const double spin_m_s[3] = {w[1] * lever_m[2] - w[2] * lever_m[1],
                                w[2] * lever_m[0] - w[0] * lever_m[2],
                                w[0] * lever_m[1] - w[1] * lever_m[0]};
    for (int j = 0; j < 3; ++j) {
      state.position_m[j] = body.position_m[j] + lever_m[j];
      state.velocity_m_s[j] = body.velocity_m_s[j] + spin_m_s[j] + carried_m_s[j];
    }
    return state;
  }

  // Q = R(q) R_mb; the mesh origin is p - Q c; the scene vertical in the mesh frame is
  // Q^T z. Without a body transform (c = 0, R_mb = I) these are R(q) and p exactly.
  Status MeshModel::row_poses(Epoch epoch,
                              const double* times_s,
                              std::size_t count,
                              MeshRowPose* out,
                              PoseScratch& scratch) const noexcept {
    if (!kinematics_) return invalid("complex scene mesh has no kinematics");
    if (count == 0) return success();
    if (scratch.positions_m.size() < 3 * count || scratch.velocities_m_s.size() < 3 * count ||
        scratch.attitudes.size() < 4 * count || scratch.angular_velocities.size() < 3 * count)
      return invalid("complex scene pose scratch is too small");
    const auto rows = static_cast<std::int64_t>(count);
    const TensorView
        times{const_cast<double*>(times_s), DType::f64, Device::host, 1, 0, -1, {rows}};
    const auto rows_of = [rows](std::vector<double>& data, std::int64_t width) {
      return TensorView{data.data(), DType::f64, Device::host, 2, 0, -1, {rows, width}};
    };
    const Status status = kinematics_->pose(epoch,
                                            times,
                                            rows_of(scratch.positions_m, 3),
                                            rows_of(scratch.velocities_m_s, 3),
                                            rows_of(scratch.attitudes, 4),
                                            rows_of(scratch.angular_velocities, 3));
    if (!is_ok(status)) return status;

    for (std::size_t row = 0; row < count; ++row) {
      MeshRowPose& pose = out[row];
      const double quaternion[4] = {scratch.attitudes[4 * row],
                                    scratch.attitudes[4 * row + 1],
                                    scratch.attitudes[4 * row + 2],
                                    scratch.attitudes[4 * row + 3]};
      const double length = quaternion_length(quaternion);
      if (!std::isfinite(length) || !(length > 0))
        return invalid("complex scene kinematics attitude is not a finite quaternion");
      double body[3][3];
      quaternion_rotation(quaternion, length, body);
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
          pose.rotation[i][j] = body[i][0] * body_rotation_[0][j] +
                                body[i][1] * body_rotation_[1][j] +
                                body[i][2] * body_rotation_[2][j];
      for (int i = 0; i < 3; ++i) {
        const double turned_center_m = pose.rotation[i][0] * rotation_center_m_[0] +
                                       pose.rotation[i][1] * rotation_center_m_[1] +
                                       pose.rotation[i][2] * rotation_center_m_[2];
        pose.body_origin_m[i] = scratch.positions_m[3 * row + i];
        pose.origin_m[i] = pose.body_origin_m[i] - turned_center_m;
        pose.velocity_m_s[i] = scratch.velocities_m_s[3 * row + i];
        pose.angular_velocity[i] = scratch.angular_velocities[3 * row + i];
        if (!std::isfinite(pose.origin_m[i]) || !std::isfinite(pose.velocity_m_s[i]) ||
            !std::isfinite(pose.angular_velocity[i]))
          return invalid("complex scene mesh pose is not finite");
      }
      pose.up_local = {pose.rotation[2][0], pose.rotation[2][1], pose.rotation[2][2]};
    }
    return success();
  }

  // The contiguous views below rely on these layouts.
  static_assert(sizeof(Vec3) == 3 * sizeof(double));
  static_assert(sizeof(std::array<std::uint32_t, 3>) == 3 * sizeof(std::uint32_t));

  std::int64_t MeshModel::mesh_vertex_count() const noexcept {
    return static_cast<std::int64_t>(mesh_.vertices_m.size());
  }

  const double* MeshModel::mesh_vertices_m() const noexcept {
    return mesh_.vertices_m.empty() ? nullptr : mesh_.vertices_m.front().data();
  }

  std::int64_t MeshModel::mesh_triangle_count() const noexcept {
    return static_cast<std::int64_t>(mesh_.triangles.size());
  }

  const std::uint32_t* MeshModel::mesh_triangles() const noexcept {
    return mesh_.triangles.empty() ? nullptr : mesh_.triangles.front().data();
  }

  std::int64_t MeshModel::mesh_open_edge_count() const noexcept {
    return static_cast<std::int64_t>(open_edges_);
  }

  Status MeshModel::mesh_poses(Epoch epoch,
                               const double* times_s,
                               std::int64_t count,
                               RigidPose* out) const noexcept {
    if (source_ != SceneSource::mesh) return invalid("complex scene mesh has no mesh source");
    if (count < 0 || (count > 0 && (times_s == nullptr || out == nullptr)))
      return invalid("complex scene mesh poses need times and outputs");
    try {
      const auto rows = static_cast<std::size_t>(count);
      PoseScratch scratch(rows);
      std::vector<MeshRowPose> poses(rows);
      const Status status = row_poses(epoch, times_s, rows, poses.data(), scratch);
      if (!is_ok(status)) return status;
      for (std::size_t row = 0; row < rows; ++row)
        for (int i = 0; i < 3; ++i) {
          out[row].origin_m[i] = poses[row].origin_m[i];
          for (int j = 0; j < 3; ++j) out[row].rotation[i][j] = poses[row].rotation[i][j];
        }
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene mesh pose allocation failed");
    }
  }

  Status MeshModel::load_mesh() noexcept {
    try {
      mesh_ = {};
      const MeshSourceConfig& config = mesh_source_;
      if (!config.obj_path.empty()) {
        const Status status = file_status(load_obj(config.obj_path, mesh_),
                                          "complex scene mesh obj file cannot be read");
        if (!is_ok(status)) return status;
      } else {
        switch (config.shape) {
          case ProceduralShape::plate:
            mesh_ = make_plate(config.sizes_m[0], config.sizes_m[1], config.count);
            break;
          case ProceduralShape::box:
            mesh_ = make_box(config.sizes_m[0], config.sizes_m[1], config.sizes_m[2]);
            break;
          case ProceduralShape::dihedral:
            mesh_ = make_dihedral(config.sizes_m[0], config.sizes_m[1], config.count);
            break;
          case ProceduralShape::trihedral:
            mesh_ = make_trihedral(config.sizes_m[0], config.count);
            break;
          case ProceduralShape::sphere:
            mesh_ = make_sphere(config.sizes_m[0], config.count);
            break;
        }
        if (mesh_.triangles.empty())
          return invalid("complex scene procedural mesh arguments give no triangles");
      }
      return load_mesh_materials();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene mesh allocation failed");
    } catch (...) {
      return invalid("complex scene mesh could not be loaded");
    }
  }

  // Without a table every material is PEC. With one, each mesh material label
  // selects the table entry of the same name, or with a material map the entry its
  // catalog_material names. A label the map omits (catalog_material null) loses its
  // faces; its material slot holds an unused PEC placeholder.
  Status MeshModel::load_mesh_materials() noexcept {
    try {
      materials_.clear();
      if (mesh_source_.materials_path.empty()) {
        for (const std::string& name : mesh_.material_names)
          materials_.push_back(Material{name, true, {1, 0}});
      } else {
        std::vector<Material> table;
        Status status = file_status(
            load_materials(mesh_source_.materials_path, mesh_source_.material_frequency_hz, table),
            "complex scene mesh materials file cannot be read");
        if (!is_ok(status)) return status;
        std::vector<MaterialMapEntry> map;
        if (!mesh_source_.material_map_path.empty()) {
          status = file_status(load_material_map(mesh_source_.material_map_path, map),
                               "complex scene mesh material_map file cannot be read");
          if (!is_ok(status)) return status;
        }

        std::vector<bool> omitted(mesh_.material_names.size(), false);
        for (std::size_t id = 0; id < mesh_.material_names.size(); ++id) {
          std::string catalog_name = mesh_.material_names[id];
          const MaterialMapEntry* mapped = nullptr;
          if (!mesh_source_.material_map_path.empty()) {
            for (const MaterialMapEntry& entry : map)
              if (entry.label == catalog_name) {
                mapped = &entry;
                break;
              }
            if (!mapped)
              return invalid(
                  "complex scene mesh: an OBJ usemtl label has no entry in material_map");
            if (mapped->omitted) {
              omitted[id] = true;
              materials_.push_back(Material{catalog_name, true, {1, 0}});
              continue;
            }
            catalog_name = mapped->catalog_material;
          }

          const Material* match = nullptr;
          for (const Material& entry : table)
            if (entry.name == catalog_name) {
              match = &entry;
              break;
            }
          if (!match)
            return invalid(
                "complex scene mesh: a material name (OBJ usemtl label or material_map "
                "catalog_material) has no entry in the materials file");
          materials_.push_back(*match);
          // A label's diffuse override applies to its own material slot only.
          if (mapped && mapped->diffuse) {
            const Status applied =
                apply_diffuse_override(*mapped->diffuse, materials_.back().diffuse);
            if (!is_ok(applied))
              return invalid("complex scene mesh: a material_map diffuse override is invalid");
          }
        }
        if (mesh_.material_ids.size() != mesh_.triangles.size())
          return invalid("complex scene mesh needs one material id per triangle");
        remove_omitted_faces(omitted);
      }

      for (const Material& material : materials_) {
        const Status status = validate_po_material(material);
        if (!is_ok(status)) return status;
      }
      if (mesh_.material_ids.size() != mesh_.triangles.size())
        return invalid("complex scene mesh needs one material id per triangle");
      for (const std::uint32_t id : mesh_.material_ids)
        if (id >= materials_.size())
          return invalid("complex scene mesh material id has no material");
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene material allocation failed");
    }
  }

  // Drops the faces whose material is omitted and the vertices only they used, keeping
  // the order of the rest.
  void MeshModel::remove_omitted_faces(const std::vector<bool>& omitted) {
    bool any = false;
    for (const std::uint32_t id : mesh_.material_ids)
      any = any || (id < omitted.size() && omitted[id]);
    if (!any) return;

    constexpr std::uint32_t kUnused = std::numeric_limits<std::uint32_t>::max();
    TriangleMesh kept;
    kept.material_names = mesh_.material_names;
    std::vector<std::uint32_t> new_index(mesh_.vertices_m.size(), kUnused);
    for (std::size_t triangle = 0; triangle < mesh_.triangles.size(); ++triangle) {
      const std::uint32_t id = mesh_.material_ids[triangle];
      if (id < omitted.size() && omitted[id]) continue;
      std::array<std::uint32_t, 3> corners = mesh_.triangles[triangle];
      for (std::uint32_t& vertex : corners) {
        if (vertex >= mesh_.vertices_m.size()) continue;  // rejected later by the checks
        if (new_index[vertex] == kUnused) {
          new_index[vertex] = static_cast<std::uint32_t>(kept.vertices_m.size());
          kept.vertices_m.push_back(mesh_.vertices_m[vertex]);
        }
        vertex = new_index[vertex];
      }
      kept.triangles.push_back(corners);
      kept.material_ids.push_back(id);
    }
    mesh_ = std::move(kept);
  }

  Status MeshModel::elapsed_seconds(Epoch block_epoch,
                                    double offset_s,
                                    double& elapsed_s) const noexcept {
    std::int64_t difference_ns = 0;
    if (!internal::subtract_epoch_ns(block_epoch.gps_ns, epoch_.gps_ns, difference_ns))
      return invalid("complex scene relative epoch overflows");
    if (!std::isfinite(offset_s)) return invalid("complex scene time offset is nonfinite");

    double value_s = static_cast<double>(difference_ns) * 1e-9;
    value_s += offset_s;
    elapsed_s = value_s;
    return success();
  }

  SolverSettings::SolverSettings(const Params& params, SolverMethod method) : method_(method) {
    // Controls of another method are refused rather than ignored.
    for (const char* key :
         {"polarization", "max_tile_m", "shadowing", "max_chunk_entries", "diffuse"})
      require(method_ != SolverMethod::points || find_present(params, key) == nullptr,
              "complex scene solver polarization, max_tile_m, shadowing, max_chunk_entries and "
              "diffuse are only used by methods po and sbr");
    for (const char* key : {"max_tile_m", "shadowing", "max_chunk_entries", "diffuse"})
      require(method_ != SolverMethod::table || find_present(params, key) == nullptr,
              "complex scene solver max_tile_m, shadowing, max_chunk_entries and diffuse are "
              "not used by method table, whose table holds the scattering");
    for (const char* key : {"max_bounces", "max_paths_per_row", "discovery"})
      require(method_ == SolverMethod::sbr || find_present(params, key) == nullptr,
              "complex scene solver max_bounces, max_paths_per_row and discovery are only used "
              "by method sbr");

    if (const Params* chunk = find_present(params, "max_chunk_entries")) {
      require(chunk->kind == ParamKind::integer && chunk->value.integer >= kMinimumChunkEntries &&
                  chunk->value.integer <= kMaximumChunkEntries &&
                  (chunk->value.integer & (chunk->value.integer - 1)) == 0,
              "complex scene solver max_chunk_entries must be a power of two in 256..2^24");
      max_chunk_entries_ = static_cast<std::size_t>(chunk->value.integer);
    }

    // The one co-polarized amplitude of po and sbr must match the antennas, so it is never
    // assumed.
    require(method_ == SolverMethod::points || find_present(params, "polarization") != nullptr,
            "complex scene solver polarization (hh or vv, matching the antennas) is required");
    if (const Params* polarization = find_present(params, "polarization")) {
      require(polarization->kind == ParamKind::string,
              "complex scene solver polarization must be hh or vv");
      if (equal(polarization->value.string, "hh"))
        polarization_ = Polarization::hh;
      else if (equal(polarization->value.string, "vv"))
        polarization_ = Polarization::vv;
      else
        throw ParamError{"complex scene solver polarization must be hh or vv"};
    }

    if (const Params* max_tile = find_present(params, "max_tile_m")) {
      max_tile_m_ = number(*max_tile);
      require(max_tile_m_ > 0, "complex scene solver max_tile_m must be > 0");
    }
    require(method_ == SolverMethod::points || method_ == SolverMethod::table || max_tile_m_ > 0,
            "complex scene solver methods po and sbr need max_tile_m");

    if (const Params* shadowing = find_present(params, "shadowing")) {
      require(shadowing->kind == ParamKind::boolean,
              "complex scene solver shadowing must be true or false");
      shadowing_ = shadowing->value.boolean;
    }

    if (const Params* diffuse = find_present(params, "diffuse")) read_diffuse(*diffuse);

    if (method_ == SolverMethod::sbr) read_sbr_controls(params);
  }

  void SolverSettings::read_diffuse(const Params& diffuse) {
    require(diffuse.kind == ParamKind::object, "complex scene solver diffuse must be an object");
    if (const Params* enabled = find_present(diffuse, "enabled")) {
      require(enabled->kind == ParamKind::boolean,
              "complex scene solver diffuse.enabled must be true or false");
      diffuse_.enabled = enabled->value.boolean;
    }
    if (const Params* density = find_present(diffuse, "density_per_m2")) {
      diffuse_.density_per_m2 = number(*density);
      require(diffuse_.density_per_m2 > 0 && std::isfinite(diffuse_.density_per_m2),
              "complex scene solver diffuse.density_per_m2 must be finite and > 0");
    }
    if (const Params* seed = find_present(diffuse, "seed")) {
      require(seed->kind == ParamKind::integer && seed->value.integer >= 0,
              "complex scene solver diffuse.seed must be an integer >= 0");
      diffuse_.seed = static_cast<std::uint64_t>(seed->value.integer);
    }
  }

  // The messages below state the solver limits as text; keep them equal.
  static_assert(kMaxBounces == 8 && kMaxRefinementLevels == 8 && kMinLaunchNodes == 64 &&
                    kMaxLaunchNodes == (std::size_t{1} << 26),
                "update the SBR limits in the solver messages and schema description");

  void SolverSettings::read_sbr_controls(const Params& params) {
    evaluation_.polarization = polarization_;
    if (const Params* bounces = find_present(params, "max_bounces")) {
      require(bounces->kind == ParamKind::integer && bounces->value.integer >= 2 &&
                  bounces->value.integer <= kMaxBounces,
              "complex scene solver max_bounces must be an integer in 2..8");
      discovery_.max_bounces = static_cast<int>(bounces->value.integer);
    }

    // Required by sbr's schema; scene_sbr's leaves it unset with a surface
    // (use_surface_defaults).
    if (const Params* paths = find_present(params, "max_paths_per_row")) {
      require(paths->kind == ParamKind::integer && paths->value.integer > 0 &&
                  paths->value.integer <= kMaximumPathsPerRow,
              "complex scene solver max_paths_per_row must be an integer in 1..2^24");
      max_paths_per_row_ = static_cast<std::size_t>(paths->value.integer);
    }

    if (const Params* discovery = find_present(params, "discovery")) read_discovery(*discovery);
    require(discovery_.launch_nodes > 0 || discovery_.facet_seed_rays > 0,
            "complex scene solver discovery needs the grid (launch_nodes > 0) or facet seeds");
    require(discovery_.refinement_levels == 0 || discovery_.launch_nodes > 0,
            "complex scene solver discovery refinement_levels needs the grid");
  }

  void SolverSettings::read_discovery(const Params& discovery) {
    require(discovery.kind == ParamKind::object,
            "complex scene solver discovery must be an object");
    const Params* anchors = find_present(discovery, "anchors");
    const Params* coverage = find_present(discovery, "coverage_rad");
    require(anchors == nullptr || coverage == nullptr,
            "complex scene solver discovery takes anchors or coverage_rad, not both");
    if (anchors) {
      require(anchors->kind == ParamKind::integer && anchors->value.integer >= 2,
              "complex scene solver discovery anchors must be an integer >= 2");
      discovery_anchors_ = anchors->value.integer;
    }
    if (coverage) {
      discovery_coverage_rad_ = number(*coverage);
      require(discovery_coverage_rad_ > 0 && std::isfinite(discovery_coverage_rad_),
              "complex scene solver discovery coverage_rad must be a positive angle");
    }
    if (const Params* grid = find_present(discovery, "grid")) {
      require(grid->kind == ParamKind::object,
              "complex scene solver discovery grid must be an object");
      if (const Params* nodes = find_present(*grid, "launch_nodes")) {
        require(nodes->kind == ParamKind::integer &&
                    (nodes->value.integer == 0 ||
                     (nodes->value.integer >= static_cast<std::int64_t>(kMinLaunchNodes) &&
                      nodes->value.integer <= static_cast<std::int64_t>(kMaxLaunchNodes))),
                "complex scene solver discovery grid launch_nodes must be 0 or an integer in "
                "64..2^26");
        discovery_.launch_nodes = static_cast<std::size_t>(nodes->value.integer);
        launch_nodes_set_ = true;
      }
      if (const Params* levels = find_present(*grid, "refinement_levels")) {
        require(levels->kind == ParamKind::integer && levels->value.integer >= 0 &&
                    levels->value.integer <= kMaxRefinementLevels,
                "complex scene solver discovery grid refinement_levels must be an integer in 0..8");
        discovery_.refinement_levels = static_cast<int>(levels->value.integer);
        refinement_set_ = true;
      }
    }
    if (const Params* seeds = find_present(discovery, "facet_seeds")) {
      require(seeds->kind == ParamKind::object,
              "complex scene solver discovery facet_seeds must be an object");
      if (const Params* rays = find_present(*seeds, "rays")) {
        require(
            rays->kind == ParamKind::integer &&
                (rays->value.integer == 0 || rays->value.integer == 1 || rays->value.integer == 4),
            "complex scene solver discovery facet_seeds rays must be 0, 1 or 4");
        discovery_.facet_seed_rays = static_cast<int>(rays->value.integer);
        facet_seeds_set_ = true;
      }
    }
    if (const Params* receiver = find_present(discovery, "from_receiver")) {
      require(receiver->kind == ParamKind::boolean,
              "complex scene solver discovery from_receiver must be true or false");
      discovery_.from_receiver = receiver->value.boolean;
      receiver_set_ = true;
    }
  }

  void SolverSettings::use_surface_defaults() noexcept {
    if (max_paths_per_row_ == 0) max_paths_per_row_ = kSurfacePathsPerRow;
    // Refinement needs the grid: an explicit launch_nodes 0 keeps refinement off.
    if (!launch_nodes_set_) discovery_.launch_nodes = kSurfaceLaunchNodes;
    if (!refinement_set_ && discovery_.launch_nodes > 0)
      discovery_.refinement_levels = kSurfaceRefinementLevels;
    if (!facet_seeds_set_) discovery_.facet_seed_rays = kSurfaceFacetSeedRays;
    if (!receiver_set_) discovery_.from_receiver = true;
  }

  Status register_mesh_model(Registry& registry) noexcept {
    ModelRegistration registration{kMeshInfo,
                                   &mesh_schema(),
                                   {nullptr,
                                    [](void*, const Params& params, IModel*& out) noexcept {
                                      return create_model<MeshModel>(out, params);
                                    },
                                    delete_model},
                                   {}};
    registration.models = MeshModel::kSlots;
    registration.model_count = static_cast<std::int32_t>(std::size(MeshModel::kSlots));
    return registry.add_model(registration);
  }
}  // namespace curf::complex_scene
