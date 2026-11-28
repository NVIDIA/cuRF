// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Schema, construction, binding, prepare, pose and registration of
 * curf.terrain.placement. The device fit is in
 * placement/terrain_fit.cu.
 */
#include "placement/placement_model.hpp"

#include <algorithm>
#include <cmath>
#include <curf/core/constants.hpp>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <iterator>
#include <string_view>

#include "placement/terrain_fit.hpp"

namespace curf::terrain {
  namespace {
    constexpr std::uint32_t kTerrainSlot = 0;
    constexpr ModelSlotInfo kPlacementSlots[] = {
        {"terrain", "IEnvironmentModel", 1, 0, kEnvElevation}};

    // pose() copies values cached at prepare, so calls may overlap freely.
    constexpr ModelInfo kPlacementInfo{"curf.terrain.placement",
                                       "IKinematics",
                                       1,
                                       0,
                                       0,
                                       ReusePolicy::immutable_model};

    // ---- Schema ----

    constexpr ParamSchema kLengthSchema{.type = ParamType::real,
                                        .dimension = ParamDimension::length};

    constexpr ParamSchema kEntitySchema{
        .type = ParamType::integer,
        .description = param_string("Entity this pose drives (IKinematics::entity_id), an "
                                    "integer > 0 (default 1)."),
        .has_minimum = true,
        .minimum = integer_value(1)};
    constexpr ParamSchema kPositionSchema{
        .type = ParamType::list,
        .description = param_string("Footprint center [x, y] in m in the scene ENU frame, from "
                                    "the run anchor (the frame of the surface's origin_m)."),
        .element = &kLengthSchema,
        .min_items = 2,
        .has_max_items = true,
        .max_items = 2};
    constexpr ParamSchema kHeadingSchema{
        .type = ParamType::real,
        .description = param_string("Azimuth of body x in degrees, counterclockwise from +x "
                                    "toward +y; any finite value (default 0).")};
    constexpr Params kModeNames[] = {string_value("upright"), string_value("conform")};
    constexpr ParamSchema kModeSchema{
        .type = ParamType::string,
        .description = param_string("upright: vertical, the base at the lowest terrain under "
                                    "the footprint; conform: pitch and roll of the plane fitted "
                                    "to the terrain under the footprint (default upright)."),
        .enum_values = kModeNames,
        .enum_count = std::size(kModeNames)};
    constexpr ParamSchema kFootprintSchema{
        .type = ParamType::list,
        .description = param_string("Footprint [length, width] in m, length along body x and "
                                    "width along body y, each > 0."),
        .element = &kLengthSchema,
        .min_items = 2,
        .has_max_items = true,
        .max_items = 2};
    constexpr ParamSchema kHeightSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string("Object top above its base in m, > 0 (the clutter's "
                                    "object shadows).")};
    constexpr ParamSchema kBaseOffsetSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string("Added to the pose z in m; negative sinks a foundation "
                                    "(default 0).")};
    constexpr ParamField kPlacementFields[] = {
        {.name = param_string("entity_id"), .schema = &kEntitySchema},
        {.name = param_string("position_m"), .schema = &kPositionSchema, .required = true},
        {.name = param_string("heading_deg"), .schema = &kHeadingSchema},
        {.name = param_string("mode"), .schema = &kModeSchema},
        {.name = param_string("footprint_m"), .schema = &kFootprintSchema, .required = true},
        {.name = param_string("height_m"), .schema = &kHeightSchema, .required = true},
        {.name = param_string("base_offset_m"), .schema = &kBaseOffsetSchema}};
    constexpr ParamSchema kPlacementSchema{
        .type = ParamType::object,
        .description = param_string("Static pose of an object on curf.terrain.surface (bound "
                                    "in the terrain slot), for curf.complex_scene.mesh."),
        .fields = kPlacementFields,
        .field_count = std::size(kPlacementFields)};

    // ---- Attitude: Hamilton quaternions [w, x, y, z], body to scene ----

    using Quaternion = std::array<double, 4>;

    Quaternion multiply(const Quaternion& a, const Quaternion& b) {
      return {a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
              a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
              a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
              a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]};
    }

    // Rotation by angle_rad about body axis 0 (x), 1 (y) or 2 (z).
    Quaternion about_axis(int axis, double angle_rad) {
      Quaternion q{std::cos(0.5 * angle_rad), 0.0, 0.0, 0.0};
      q[1 + axis] = std::sin(0.5 * angle_rad);
      return q;
    }

    // A dense host f64 view of [rows] (width 0) or [rows, width].
    bool host_f64(const TensorView& view, std::int64_t rows, std::int64_t width) noexcept {
      if (view.dtype != DType::f64 ||
          (view.device != Device::host && view.device != Device::host_pinned) ||
          (view.data == nullptr && rows > 0))
        return false;
      if (width == 0) return view.rank == 1 && view.shape[0] == rows;
      return view.rank == 2 && view.shape[0] == rows && view.shape[1] == width;
    }
  }  // namespace

  TerrainPlacementModel::TerrainPlacementModel(const Params& params) {
    const std::int64_t entity = integer(params, "entity_id", 1);
    require(entity > 0, "placement entity_id must be positive");
    entity_id_ = static_cast<std::uint64_t>(entity);

    const ParamList position = list(get(params, "position_m"), 2, 2);
    const double x_m = number(position.data[0]);
    const double y_m = number(position.data[1]);
    heading_rad_ = real(params, "heading_deg", 0.0) * kPi / 180.0;
    if (const Params* mode = find(params, "mode")) {
      const ParamString name = text(*mode);
      require(equal(name, "upright") || equal(name, "conform"), "placement mode is unknown");
      mode_ = equal(name, "conform") ? PlacementMode::conform : PlacementMode::upright;
    }

    const ParamList sides = list(get(params, "footprint_m"), 2, 2);
    const double length_m = number(sides.data[0]);
    const double width_m = number(sides.data[1]);
    require(length_m > 0.0 && width_m > 0.0, "placement footprint sides must be positive");
    height_m_ = number(get(params, "height_m"));
    require(height_m_ > 0.0, "placement height_m must be positive");
    base_offset_m_ = real(params, "base_offset_m", 0.0);

    footprint_ = make_footprint(x_m, y_m, heading_rad_, length_m, width_m);
    position_m_ = {x_m, y_m, 0.0};
  }

  ModelInfo TerrainPlacementModel::info() const noexcept { return kPlacementInfo; }

  Status TerrainPlacementModel::bind(const ModelBindings& bindings) noexcept {
    if (layers_ != nullptr || prepared_) return invalid("placement is already bound");
    if (bindings.count != 1 || bindings.size(kTerrainSlot) != 1)
      return invalid("placement needs exactly one model in its terrain slot");
    const IModel* model = bindings.at(kTerrainSlot);
    const auto* environment = dynamic_cast<const IEnvironmentModel*>(model);
    if (environment == nullptr) return invalid("placement terrain is not an environment model");
    const ITerrainLayers* layers = terrain_layers_of(model);
    if (layers == nullptr) return invalid("placement terrain must be curf.terrain.surface");
    if (!footprint_inside(layers->layer_grid(), footprint_))
      return invalid("placement footprint has a corner outside the terrain");
    layers_ = layers;
    environment_ = environment;
    return success();
  }

  Status TerrainPlacementModel::prepare(const RunContext& run) noexcept {
    if (prepared_) return invalid("placement is already prepared");
    if (layers_ == nullptr) return invalid("placement has no terrain binding");
    LayerViews views{};
    Status status = layers_->layer_views(views);
    if (!is_ok(status)) return status;
    if (run.device != views.device)
      return invalid("placement runs on another device than its terrain");
    if (!footprint_inside(views.grid, footprint_))
      return invalid("placement footprint has a corner outside the terrain");

    double base_z_m = 0.0;
    Quaternion attitude{};
    if (mode_ == PlacementMode::upright) {
      status = terrain_minimum(views, footprint_, base_z_m);
      if (!is_ok(status)) return status;
      attitude = about_axis(2, heading_rad_);
    } else {
      TerrainPlane plane{};
      status = terrain_plane(views, footprint_, plane);
      if (!is_ok(status)) return status;
      base_z_m = plane.height_m;
      slope_along_ = plane.slope_along;
      slope_across_ = plane.slope_across;
      // Body x stays in the vertical plane of the heading and in the fitted plane, body y in
      // the fitted plane: positive pitch puts the bow down, positive roll raises port.
      const double pitch_rad = -std::atan(slope_along_);
      const double roll_rad =
          std::atan(slope_across_ / std::sqrt(1.0 + slope_along_ * slope_along_));
      attitude = multiply(multiply(about_axis(2, heading_rad_), about_axis(1, pitch_rad)),
                          about_axis(0, roll_rad));
    }
    const double z_m = base_z_m + base_offset_m_;
    bool finite = std::isfinite(z_m);
    for (const double component : attitude) finite = finite && std::isfinite(component);
    if (!finite) return failure(StatusCode::internal, "placement pose is not finite");
    position_m_[2] = z_m;
    attitude_ = attitude;
    prepared_ = true;
    return success();
  }

  // Every view and time is checked before any row is written, so a refusal leaves the outputs
  // untouched.
  Status TerrainPlacementModel::pose(Epoch /*epoch*/,
                                     const TensorView& t_s,
                                     TensorView pos,
                                     TensorView vel,
                                     TensorView attitude,
                                     TensorView angular_velocity) const noexcept {
    if (!prepared_) return invalid("placement is not prepared");
    if (t_s.rank != 1) return invalid("placement times must be f64 [N] on the host");
    const std::int64_t rows = t_s.shape[0];
    if (rows < 0 || !host_f64(t_s, rows, 0))
      return invalid("placement times must be f64 [N] on the host");
    const bool rates = !angular_velocity.empty();
    if (!host_f64(pos, rows, 3) || !host_f64(vel, rows, 3) || !host_f64(attitude, rows, 4) ||
        (rates && !host_f64(angular_velocity, rows, 3)))
      return invalid("placement pose outputs must be host f64 [N, 3], [N, 3], [N, 4] and [N, 3]");
    const auto* times_s = static_cast<const double*>(t_s.data);
    for (std::int64_t i = 0; i < rows; ++i)
      if (!std::isfinite(times_s[i])) return invalid("placement times must be finite");

    auto* position = static_cast<double*>(pos.data);
    auto* velocity = static_cast<double*>(vel.data);
    auto* rotation = static_cast<double*>(attitude.data);
    auto* rate = static_cast<double*>(angular_velocity.data);
    for (std::int64_t i = 0; i < rows; ++i) {
      std::copy(position_m_.begin(), position_m_.end(), position + 3 * i);
      std::fill_n(velocity + 3 * i, 3, 0.0);
      std::copy(attitude_.begin(), attitude_.end(), rotation + 4 * i);
      if (rates) std::fill_n(rate + 3 * i, 3, 0.0);
    }
    return success();
  }

  Status TerrainPlacementModel::object_shape(TerrainObjectShape& out) const noexcept {
    if (!prepared_) return invalid("placement is not prepared");
    out = {{footprint_.center_m[0], footprint_.center_m[1]},
           {footprint_.along[0], footprint_.along[1]},
           {footprint_.across[0], footprint_.across[1]},
           footprint_.length_m,
           footprint_.width_m,
           position_m_[2],
           slope_along_,
           slope_across_,
           height_m_,
           entity_id_};
    return success();
  }

  Status register_placement_model(Registry& registry) noexcept {
    return registry.add_model({kPlacementInfo,
                               &kPlacementSchema,
                               {nullptr,
                                [](void*, const Params& params, IModel*& out) noexcept {
                                  return create_model<TerrainPlacementModel>(out, params);
                                },
                                delete_model},
                               {},
                               kPlacementSlots,
                               static_cast<std::int32_t>(std::size(kPlacementSlots))});
  }
}  // namespace curf::terrain
