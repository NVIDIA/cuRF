// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief test.surface.plane and test.surface.reflective_plane (see plane_surface.hpp): flat
 *        or tilted static test surfaces for test_surfaces.py, with optional per-x materials.
 *        Only public SDK headers are used; it is built out of tree against the installed SDK.
 */
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <curf/core/diagnostics.hpp>
#include <curf/core/status.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <iterator>
#include <limits>
#include <new>
#include <string>

#include "plane_surface.hpp"

namespace ship_sea_test {
  namespace {
    using namespace curf;

    constexpr ParamString text(const char* value) {
      std::size_t size = 0;
      while (value[size]) ++size;
      return {value, size};
    }

    constexpr std::size_t kMaximumMaterials = 16;

    // Schema.
    constexpr ParamSchema kRealSchema{.type = ParamType::real};
    constexpr ParamSchema kPairSchema{.type = ParamType::list,
                                      .element = &kRealSchema,
                                      .min_items = 2,
                                      .has_max_items = true,
                                      .max_items = 2};
    constexpr ParamField kAreaFields[] = {
        {.name = text("x"), .schema = &kPairSchema, .required = true},
        {.name = text("y"), .schema = &kPairSchema, .required = true}};
    constexpr ParamSchema kAreaSchema{.type = ParamType::object,
                                      .description = text("Closed rectangle {x: [lo, hi], "
                                                          "y: [lo, hi]} (m); NaN outside."),
                                      .fields = kAreaFields,
                                      .field_count = std::size(kAreaFields)};
    constexpr ParamSchema kFieldNameSchema{.type = ParamType::string};
    constexpr ParamSchema kFieldsSchema{
        .type = ParamType::list,
        .description = text("elevation, orbital_velocity, displacement (default [elevation])."),
        .element = &kFieldNameSchema,
        .min_items = 1,
        .has_max_items = true,
        .max_items = 3};
    constexpr ParamSchema kMomentsSchema{.type = ParamType::string,
                                         .description = text("not_supported (default) or zero.")};
    constexpr ParamField kMaterialFields[] = {
        {.name = text("x_m"), .schema = &kPairSchema, .required = true},
        {.name = text("permittivity"), .schema = &kPairSchema, .required = true},
        {.name = text("rms_height_m"), .schema = &kRealSchema, .required = true}};
    constexpr ParamSchema kMaterialSchema{.type = ParamType::object,
                                          .fields = kMaterialFields,
                                          .field_count = std::size(kMaterialFields)};
    constexpr ParamSchema kMaterialsSchema{
        .type = ParamType::list,
        .description = text("Closed x intervals with (Re eps, Im eps) and sigma_h; first match."),
        .element = &kMaterialSchema,
        .min_items = 1,
        .has_max_items = true,
        .max_items = kMaximumMaterials};
    // With require_anchor_z set, every row of a call whose anchor z is not that value is NaN.
    constexpr ParamSchema kAnchorZSchema{
        .type = ParamType::real,
        .description = text("The only anchor z the calls accept; NaN rows otherwise.")};
    constexpr ParamField kPlaneFields[] = {
        {.name = text("height_m"), .schema = &kRealSchema},
        {.name = text("gradient"), .schema = &kPairSchema},
        {.name = text("area_m"), .schema = &kAreaSchema},
        {.name = text("fields"), .schema = &kFieldsSchema},
        {.name = text("moments"), .schema = &kMomentsSchema},
        {.name = text("require_anchor_z"), .schema = &kAnchorZSchema}};
    constexpr ParamField kReflectiveFields[] = {
        {.name = text("height_m"), .schema = &kRealSchema},
        {.name = text("gradient"), .schema = &kPairSchema},
        {.name = text("area_m"), .schema = &kAreaSchema},
        {.name = text("fields"), .schema = &kFieldsSchema},
        {.name = text("moments"), .schema = &kMomentsSchema},
        {.name = text("require_anchor_z"), .schema = &kAnchorZSchema},
        {.name = text("materials"), .schema = &kMaterialsSchema, .required = true}};
    constexpr ParamSchema kPlaneSchema{
        .type = ParamType::object,
        .description = text("Test surface: z = height_m + a x + b y (FP64, rounded once)."),
        .fields = kPlaneFields,
        .field_count = std::size(kPlaneFields)};
    constexpr ParamSchema kReflectiveSchema{
        .type = ParamType::object,
        .description = text("Test surface with ISurfaceReflectivity materials."),
        .fields = kReflectiveFields,
        .field_count = std::size(kReflectiveFields)};

    constexpr ModelInfo kPlaneInfo{"test.surface.plane",
                                   "IEnvironmentModel",
                                   1,
                                   0,
                                   kEnvElevation,
                                   ReusePolicy::immutable_model};
    constexpr ModelInfo kReflectiveInfo{"test.surface.reflective_plane",
                                        "IEnvironmentModel",
                                        1,
                                        0,
                                        kEnvElevation,
                                        ReusePolicy::immutable_model};

    const Params* field(const Params& params, const char* name) noexcept {
      const ParamString key = text(name);
      if (params.kind != ParamKind::object) return nullptr;
      for (std::size_t i = 0; i < params.value.object.size; ++i) {
        const ParamEntry& entry = params.value.object.data[i];
        if (entry.name.size == key.size &&
            std::char_traits<char>::compare(entry.name.data, key.data, key.size) == 0)
          return entry.value.kind == ParamKind::null ? nullptr : &entry.value;
      }
      return nullptr;
    }

    double number(const Params& value) noexcept {
      return value.kind == ParamKind::integer ? static_cast<double>(value.value.integer)
                                              : value.value.real;
    }

    bool equal(const ParamString& value, const char* expected) noexcept {
      const ParamString key = text(expected);
      return value.size == key.size &&
             std::char_traits<char>::compare(value.data, key.data, key.size) == 0;
    }

    void read_pair(const Params& pair, double (&out)[2]) noexcept {
      out[0] = number(pair.value.list.data[0]);
      out[1] = number(pair.value.list.data[1]);
    }

    // The plane and its area (device kernels take it by value).
    struct Plane {
      double height_m = 0.0;
      double a = 0.0, b = 0.0;
      bool has_area = false;
      double x0 = 0.0, x1 = 0.0, y0 = 0.0, y1 = 0.0;
      bool require_anchor_z = false;
      double anchor_z_m = 0.0;
    };

    struct Materials {
      std::uint32_t count = 0;
      double x0[kMaximumMaterials], x1[kMaximumMaterials];
      double real[kMaximumMaterials], imaginary[kMaximumMaterials], sigma_h_m[kMaximumMaterials];
    };

    struct Settings {
      Plane plane;
      std::uint32_t fields = kEnvElevation;
      bool zero_moments = false;
      Materials materials;
    };

    // The absolute scene coordinate of a point: the anchor, then the f32 offset.
    __device__ double absolute(const double& anchor, float offset) {
      return (anchor) + double(offset);
    }

    __device__ bool inside(const Plane& plane, double x, double y) {
      return !plane.has_area || (x >= plane.x0 && x <= plane.x1 && y >= plane.y0 && y <= plane.y1);
    }

    // The anchor z the plane accepts (any without require_anchor_z).
    __device__ bool accepted(const Plane& plane, const double* anchor) {
      return !plane.require_anchor_z || (anchor[2]) == plane.anchor_z_m;
    }

    __global__ void sample_kernel(Plane plane,
                                  const float* points,
                                  const double* anchor,
                                  std::int64_t count,
                                  std::uint32_t width,
                                  bool velocity,
                                  bool displacement,
                                  float* out) {
      const std::int64_t index = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count) return;
      float* row = out + index * width;
      const float* point = points + 3 * index;
      const bool finite = isfinite(anchor[0]) && isfinite(anchor[1]) && isfinite(anchor[2]) &&
                          isfinite(point[0]) && isfinite(point[1]) && isfinite(point[2]);
      const double x_m = absolute(anchor[0], point[0]);
      const double y_m = absolute(anchor[1], point[1]);
      if (!finite || !inside(plane, x_m, y_m) || !accepted(plane, anchor)) {
        for (std::uint32_t column = 0; column < width; ++column) row[column] = nanf("");
        return;
      }
      std::uint32_t column = 0;
      row[column++] = static_cast<float>(plane.height_m + plane.a * x_m + plane.b * y_m);
      if (velocity)
        for (int axis = 0; axis < 3; ++axis) row[column++] = 0.0f;
      if (displacement)
        for (int axis = 0; axis < 2; ++axis) row[column++] = 0.0f;
    }

    __global__ void reflectivity_kernel(Plane plane,
                                        Materials materials,
                                        const float* points,
                                        const double* anchor,
                                        std::int64_t count,
                                        double* out) {
      const std::int64_t index = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count) return;
      double* row = out + 3 * index;
      const float* point = points + 3 * index;
      const bool finite = isfinite(anchor[0]) && isfinite(anchor[1]) && isfinite(anchor[2]) &&
                          isfinite(point[0]) && isfinite(point[1]) && isfinite(point[2]);
      const double x_m = absolute(anchor[0], point[0]);
      const double y_m = absolute(anchor[1], point[1]);
      row[0] = row[1] = row[2] = nan("");
      if (!finite || !inside(plane, x_m, y_m) || !accepted(plane, anchor)) return;
      for (std::uint32_t material = 0; material < materials.count; ++material)
        if (x_m >= materials.x0[material] && x_m <= materials.x1[material]) {
          row[0] = materials.real[material];
          row[1] = materials.imaginary[material];
          row[2] = materials.sigma_h_m[material];
          return;
        }
    }

    bool device_tensor(const TensorView& view,
                       DType dtype,
                       int rank,
                       std::int32_t device,
                       std::int64_t width) noexcept {
      if (view.dtype != dtype || view.device != Device::cuda || view.device_id != device ||
          view.rank != rank || view.shape[0] < 0)
        return false;
      if (rank == 2 && view.shape[1] != width) return false;
      return view.shape[0] == 0 || view.data != nullptr;
    }

    unsigned blocks_for(std::int64_t count) { return static_cast<unsigned>((count + 255) / 256); }

    class PlaneSurface : public IEnvironmentModel {
     public:
      PlaneSurface(const ModelInfo& info, const Settings& settings)
          : info_(info), settings_(settings) {}

      ModelInfo info() const noexcept override { return info_; }

      Status prepare(const RunContext& run) noexcept override {
        device_ = run.device;
        return run.device >= 0 ? success() : invalid("test surface needs a CUDA device");
      }

      std::uint32_t fields() const noexcept override { return settings_.fields; }

      Status reserve_samples(const EnvSampleCapacity& capacity, const ExecCtx&) noexcept override {
        if ((capacity.fields & ~settings_.fields) != 0 || capacity.max_points < 0)
          return invalid("test surface reserve_samples asks for a field it does not provide");
        capacity_ = std::max(capacity_, capacity.max_points);
        reserved_ = true;
        return success();
      }

      Status sample(std::uint32_t fields,
                    Epoch,
                    const TensorView& points,
                    const TensorView& anchor,
                    const TensorView&,
                    const TensorView&,
                    const EnvSampleOptions&,
                    TensorView out,
                    const ExecCtx& ctx) const noexcept override {
        if (!reserved_) return invalid("test surface sample needs reserve_samples first");
        if ((fields & ~settings_.fields) != 0 || (fields & kEnvElevation) == 0)
          return invalid("test surface sample asks for a field it does not provide");
        const bool velocity = (fields & kEnvOrbitalVelocity) != 0;
        const bool displacement = (fields & kEnvDisplacement) != 0;
        const std::uint32_t width = 1u + (velocity ? 3u : 0u) + (displacement ? 2u : 0u);
        if (!device_tensor(points, DType::f32, 2, ctx.device, 3) ||
            !device_tensor(anchor, DType::f64, 1, ctx.device, 0) || anchor.shape[0] != 3 ||
            !device_tensor(out, DType::f32, 2, ctx.device, width) ||
            out.shape[0] != points.shape[0])
          return invalid("test surface sample tensors differ");
        const std::int64_t count = points.shape[0];
        if (count > capacity_)
          return failure(StatusCode::work_limit, "test surface sample > reserved");
        if (count == 0) return success();
        sample_kernel<<<blocks_for(count), 256, 0, ctx.stream>>>(
            settings_.plane,
            static_cast<const float*>(points.data),
            static_cast<const double*>(anchor.data),
            count,
            width,
            velocity,
            displacement,
            static_cast<float*>(out.data));
        return cuda_status(cudaGetLastError());
      }

      Status grid(EnvField, const GridSpec&, Epoch, double, TensorView, const ExecCtx&)
          const noexcept override {
        return failure(StatusCode::not_supported, "test surface grid is not supported");
      }

      Status spectral_moments(const SpectralBand&,
                              TensorView out,
                              const ExecCtx& ctx) const noexcept override {
        if (!settings_.zero_moments)
          return failure(StatusCode::not_supported, "test surface has no wave spectrum");
        if (!device_tensor(out, DType::f64, 1, ctx.device, 0) || out.shape[0] != 6)
          return invalid("test surface spectral_moments out differs");
        return cuda_status(cudaMemsetAsync(out.data, 0, 6 * sizeof(double), ctx.stream));
      }

     protected:
      ModelInfo info_;
      Settings settings_;
      std::int32_t device_ = -1;
      std::int64_t capacity_ = 0;
      bool reserved_ = false;
    };

    class ReflectivePlane final : public PlaneSurface, public ISurfaceReflectivity {
     public:
      using PlaneSurface::PlaneSurface;

      Status reserve_reflectivity(std::int64_t max_points, const ExecCtx&) noexcept override {
        if (max_points < 0)
          return invalid("test surface reserve_reflectivity needs max_points >= 0");
        reflectivity_capacity_ = std::max(reflectivity_capacity_, max_points);
        reflectivity_reserved_ = true;
        return success();
      }

      Status reflectivity(double frequency_hz,
                          const TensorView& points,
                          const TensorView& anchor,
                          TensorView out,
                          const ExecCtx& ctx) const noexcept override {
        if (!(frequency_hz > 0.0) || !std::isfinite(frequency_hz))
          return invalid("test surface reflectivity frequency must be finite and > 0");
        if (!reflectivity_reserved_)
          return invalid("test surface reflectivity needs reserve_reflectivity first");
        if (!device_tensor(points, DType::f32, 2, ctx.device, 3) ||
            !device_tensor(anchor, DType::f64, 1, ctx.device, 0) || anchor.shape[0] != 3 ||
            !device_tensor(out, DType::f64, 2, ctx.device, 3) || out.shape[0] != points.shape[0])
          return invalid("test surface reflectivity tensors differ");
        const std::int64_t count = points.shape[0];
        if (count > reflectivity_capacity_)
          return failure(StatusCode::work_limit, "test surface reflectivity > reserved");
        try {
          log(LogLevel::info,
              "test.surface.reflective_plane reflectivity: " + std::to_string(count) + " points");
        } catch (...) {
          // Logging is best effort.
        }
        if (count == 0) return success();
        reflectivity_kernel<<<blocks_for(count), 256, 0, ctx.stream>>>(
            settings_.plane,
            settings_.materials,
            static_cast<const float*>(points.data),
            static_cast<const double*>(anchor.data),
            count,
            static_cast<double*>(out.data));
        return cuda_status(cudaGetLastError());
      }

     private:
      std::int64_t reflectivity_capacity_ = 0;
      bool reflectivity_reserved_ = false;
    };

    Status read_settings(const Params& params, bool reflective, Settings& out) noexcept {
      out = Settings{};
      if (const Params* height = field(params, "height_m")) out.plane.height_m = number(*height);
      if (const Params* gradient = field(params, "gradient")) {
        double pair[2];
        read_pair(*gradient, pair);
        out.plane.a = pair[0];
        out.plane.b = pair[1];
      }
      if (const Params* area = field(params, "area_m")) {
        double x[2], y[2];
        read_pair(*field(*area, "x"), x);
        read_pair(*field(*area, "y"), y);
        out.plane.has_area = true;
        out.plane.x0 = x[0];
        out.plane.x1 = x[1];
        out.plane.y0 = y[0];
        out.plane.y1 = y[1];
      }
      if (const Params* anchor_z = field(params, "require_anchor_z")) {
        out.plane.require_anchor_z = true;
        out.plane.anchor_z_m = number(*anchor_z);
      }
      if (const Params* fields = field(params, "fields")) {
        out.fields = 0;
        for (std::size_t i = 0; i < fields->value.list.size; ++i) {
          const Params& name = fields->value.list.data[i];
          if (name.kind != ParamKind::string) return invalid("test surface fields are strings");
          if (equal(name.value.string, "elevation"))
            out.fields |= kEnvElevation;
          else if (equal(name.value.string, "orbital_velocity"))
            out.fields |= kEnvOrbitalVelocity;
          else if (equal(name.value.string, "displacement"))
            out.fields |= kEnvDisplacement;
          else
            return invalid("test surface fields are elevation, orbital_velocity, displacement");
        }
      }
      if (const Params* moments = field(params, "moments")) {
        if (equal(moments->value.string, "zero"))
          out.zero_moments = true;
        else if (!equal(moments->value.string, "not_supported"))
          return invalid("test surface moments is not_supported or zero");
      }
      if (reflective) {
        const Params* materials = field(params, "materials");
        if (materials == nullptr) return invalid("test.surface.reflective_plane needs materials");
        out.materials.count = static_cast<std::uint32_t>(materials->value.list.size);
        for (std::uint32_t i = 0; i < out.materials.count; ++i) {
          const Params& material = materials->value.list.data[i];
          double x[2], permittivity[2];
          read_pair(*field(material, "x_m"), x);
          read_pair(*field(material, "permittivity"), permittivity);
          out.materials.x0[i] = x[0];
          out.materials.x1[i] = x[1];
          out.materials.real[i] = permittivity[0];
          out.materials.imaginary[i] = permittivity[1];
          out.materials.sigma_h_m[i] = number(*field(material, "rms_height_m"));
        }
      }
      return success();
    }

    Status create_plane(void*, const Params& params, IModel*& out) noexcept {
      out = nullptr;
      Settings settings{};
      const Status status = read_settings(params, false, settings);
      if (!is_ok(status)) return status;
      out = new (std::nothrow) PlaneSurface(kPlaneInfo, settings);
      return out ? success() : failure(StatusCode::out_of_memory, "test surface allocation failed");
    }

    Status create_reflective(void*, const Params& params, IModel*& out) noexcept {
      out = nullptr;
      Settings settings{};
      const Status status = read_settings(params, true, settings);
      if (!is_ok(status)) return status;
      out = new (std::nothrow) ReflectivePlane(kReflectiveInfo, settings);
      return out ? success() : failure(StatusCode::out_of_memory, "test surface allocation failed");
    }
  }  // namespace

  curf::Status register_plane_surface(curf::Registry& registry) noexcept {
    return registry.add_model(
        {kPlaneInfo,
         &kPlaneSchema,
         {nullptr, create_plane, [](void*, curf::IModel* model) noexcept { delete model; }},
         {}});
  }

  curf::Status register_reflective_plane(curf::Registry& registry) noexcept {
    return registry.add_model(
        {kReflectiveInfo,
         &kReflectiveSchema,
         {nullptr, create_reflective, [](void*, curf::IModel* model) noexcept { delete model; }},
         {}});
  }
}  // namespace ship_sea_test
