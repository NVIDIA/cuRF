// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The GPU side of curf.ocean_surface.sea: prepare, reserve_samples, sample(), grid()
 * and spectral_moments().
 *
 * Each call checks every argument's metadata before it writes anything. sample() forms the
 * FP64 times and positions on the device and lets SeaSurface write its fields straight into
 * the caller's columns, so it never touches the host. grid() evaluates one plane per
 * component and interleaves them into the caller's [.., k] tensor. Device memory that a call
 * or a reservation would add is estimated first and kept within max_device_bytes.
 */
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <curf/core/diagnostics.hpp>
#include <limits>
#include <new>
#include <string>
#include <vector>

#include "cascade/cascade_plan.hpp"
#include "model/query_support.hpp"
#include "model/sea_model.hpp"
#include "sampling/sample_inputs.hpp"
#include "sampling/sea_surface.hpp"

namespace curf::ocean_surface {
  namespace {
    // One provided EnvField: its k and the SeaSurface components in output order; the wind
    // has no SeaSurface component.
    struct FieldLayout {
      std::uint32_t field = 0;
      int components = 0;  // k
      SurfaceField surface[3]{};
      bool wind = false;
    };

    // Every provided field in ascending bit order, the column order of sample().
    constexpr FieldLayout kFieldLayouts[] = {
        {kEnvElevation, 1, {SurfaceField::elevation}},
        {kEnvSlope, 2, {SurfaceField::slope_x, SurfaceField::slope_y}},
        {kEnvOrbitalVelocity,
         3,
         {SurfaceField::velocity_u, SurfaceField::velocity_v, SurfaceField::velocity_w}},
        {kEnvWindVelocity, 2, {}, true},
        {kEnvDisplacement, 2, {SurfaceField::displacement_x, SurfaceField::displacement_y}},
        {kEnvJacobian, 1, {SurfaceField::jacobian}},
        {kEnvVelocityDivergence, 1, {SurfaceField::velocity_divergence}},
    };

    constexpr std::uint32_t kProvidedFields = kEnvElevation | kEnvSlope | kEnvOrbitalVelocity |
                                              kEnvWindVelocity | kEnvDisplacement | kEnvJacobian |
                                              kEnvVelocityDivergence;

    // A nonzero mask of provided fields.
    bool provided_mask(std::uint32_t fields) noexcept {
      return fields != 0 && (fields & ~kProvidedFields) == 0;
    }

    // invalid_argument unless field is exactly one provided bit.
    Status field_layout(EnvField field, FieldLayout& layout) noexcept {
      for (const FieldLayout& candidate : kFieldLayouts) {
        if (candidate.field == static_cast<std::uint32_t>(field)) {
          layout = candidate;
          return success();
        }
      }
      return invalid(
          "ocean surface field must be exactly one of elevation, slope, orbital velocity, "
          "wind velocity, displacement, jacobian or velocity divergence");
    }

    // K of a mask of provided fields: the sum of their k.
    int column_count(std::uint32_t fields) noexcept {
      int columns = 0;
      for (const FieldLayout& layout : kFieldLayouts)
        if ((fields & layout.field) != 0) columns += layout.components;
      return columns;
    }

    // The SeaSurface fields of a mask of provided fields.
    std::uint32_t surface_mask(std::uint32_t fields) noexcept {
      std::uint32_t mask = 0;
      for (const FieldLayout& layout : kFieldLayouts) {
        if ((fields & layout.field) == 0 || layout.wind) continue;
        for (int component = 0; component < layout.components; ++component)
          mask |= 1u << static_cast<int>(layout.surface[component]);
      }
      return mask;
    }

    // One stderr line at prepare: the expansion's rank, node count and eigenvalue range.
    void log_second_order(const SeaSurface& surface) {
      const LowRankDiagnostics* diagnostics = surface.low_rank_diagnostics();
      if (diagnostics == nullptr) return;
      // The kept eigenvalues come by decreasing |lambda|.
      const auto range = [](const std::vector<double>& values) {
        char text[128];
        if (values.empty()) return std::string("none");
        std::snprintf(text,
                      sizeof(text),
                      "largest |lambda| %.6g, smallest |lambda| %.6g",
                      values.front(),
                      values.back());
        return std::string(text);
      };
      char head[160];
      std::snprintf(head,
                    sizeof(head),
                    "curf.ocean_surface.sea: second_order rank %d node_count %d ",
                    diagnostics->rank,
                    diagnostics->node_count);
      char tail[160];
      std::snprintf(tail,
                    sizeof(tail),
                    " mean_offset_m %.6g create_peak_device_bytes %zu",
                    diagnostics->mean_offset_m,
                    diagnostics->create_peak_device_bytes);
      log(LogLevel::info,
          std::string(head) + "sum_eigenvalues (" + range(diagnostics->sum_eigenvalues) +
              ") difference_eigenvalues (" + range(diagnostics->difference_eigenvalues) + ")" +
              tail);
    }

    constexpr std::size_t kMaxBytes = std::numeric_limits<std::size_t>::max();

    std::size_t saturating_sum(std::size_t first, std::size_t second) noexcept {
      return first > kMaxBytes - second ? kMaxBytes : first + second;
    }

    // The bytes a buffer of held_bytes gains by growing to count elements of element_bytes.
    std::size_t buffer_growth(std::size_t count,
                              std::size_t element_bytes,
                              std::size_t held_bytes) noexcept {
      if (count > kMaxBytes / element_bytes) return kMaxBytes;
      const std::size_t needed = count * element_bytes;
      return needed > held_bytes ? needed - held_bytes : 0;
    }
  }  // namespace

  struct SurfaceState {
    SeaSurface surface;
    DeviceBuffer planes;  // grid(): k planes of the window, before interleaving
    // sample(), sized by reserve_samples: the absolute times and the scene positions
    // (x0, y0, x1, ...).
    DeviceBuffer times_s;
    DeviceBuffer positions_xy_m;
    bool reserved = false;
    EnvSampleCapacity capacity{};

    // Everything the model holds on the device.
    [[nodiscard]] std::size_t device_bytes() const noexcept {
      return surface.device_bytes() + planes.bytes() + times_s.bytes() + positions_xy_m.bytes();
    }
  };

  void SurfaceStateDeleter::operator()(SurfaceState* state) const noexcept { delete state; }

  Status SeaModel::prepare(const RunContext& run) noexcept {
    if (state_) return invalid("ocean surface model is already prepared");
    if (run.device < 0) return invalid("ocean surface model needs a CUDA device");

    DeviceScope scope;
    Status status = scope.enter(run.device);
    if (!is_ok(status)) return status;
    std::unique_ptr<SurfaceState, SurfaceStateDeleter> state;
    try {
      state.reset(new SurfaceState);
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "ocean surface model allocation failed");
    }

    // RunContext carries no stream; SeaSurface::create waits on a private one.
    cudaStream_t stream = nullptr;
    status = cuda_status(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (!is_ok(status)) return status;
    status = state->surface.create(parameters_, stream, max_device_bytes_);
    const Status destroyed = cuda_status(cudaStreamDestroy(stream));
    if (is_ok(status)) status = destroyed;
    if (!is_ok(status)) return status;
    // The cap also covers the second-order create, whose scratch is freed by now; the
    // surface is released before either refusal returns.
    if (state->surface.second_order_create_peak_bytes() > max_device_bytes_) {
      state.reset();
      return failure(StatusCode::work_limit,
                     "ocean surface second-order create peak exceeds max_device_bytes");
    }
    if (state->surface.device_bytes() > max_device_bytes_) {
      state.reset();
      return failure(StatusCode::work_limit,
                     "ocean surface device memory after prepare exceeds max_device_bytes");
    }
    try {
      log_second_order(state->surface);
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "ocean surface model allocation failed");
    }

    state_ = std::move(state);
    device_ = run.device;
    return success();
  }

  Status SeaModel::check_context(const ExecCtx& context) const noexcept {
    if (!state_) return invalid("ocean surface model is not prepared");
    if (context.device != device_)
      return invalid("ocean surface call device differs from the prepared device");
    return success();
  }

  Status SeaModel::reserve_samples(const EnvSampleCapacity& capacity,
                                   const ExecCtx& context) noexcept {
    Status status = check_context(context);
    if (!is_ok(status)) return status;
    if (capacity.max_points < 0 || capacity.max_times < 0)
      return invalid("ocean surface reserve_samples max_points and max_times must be >= 0");
    if (!provided_mask(capacity.fields))
      return invalid(
          "ocean surface reserve_samples fields must be a nonzero mask of provided "
          "fields");

    // A later reservation keeps what the earlier ones allowed.
    SurfaceState& state = *state_;
    EnvSampleCapacity grown = capacity;
    if (state.reserved) {
      grown.max_points = std::max(grown.max_points, state.capacity.max_points);
      grown.max_times = std::max(grown.max_times, state.capacity.max_times);
      grown.fields |= state.capacity.fields;
    }
    const auto points = static_cast<std::size_t>(grown.max_points);
    const auto times = static_cast<std::size_t>(grown.max_times);
    const std::uint32_t mask = surface_mask(grown.fields);
    std::size_t total = state.device_bytes();
    total =
        saturating_sum(total,
                       state.surface.growth_bytes(grown.max_points, grown.max_times, mask, true));
    total = saturating_sum(total, buffer_growth(times, sizeof(double), state.times_s.bytes()));
    total = saturating_sum(total,
                           buffer_growth(points <= kMaxBytes / 2 ? 2 * points : kMaxBytes,
                                         sizeof(double),
                                         state.positions_xy_m.bytes()));
    if (total > max_device_bytes_)
      return failure(StatusCode::work_limit,
                     "ocean surface reserve_samples would hold more device memory than "
                     "max_device_bytes");

    DeviceScope scope;
    status = scope.enter(device_);
    if (is_ok(status))
      status = state.times_s.reserve(std::max<std::size_t>(times, 1) * sizeof(double));
    if (is_ok(status))
      status = state.positions_xy_m.reserve(std::max<std::size_t>(2 * points, 1) * sizeof(double));
    if (is_ok(status))
      status =
          state.surface.reserve_points(grown.max_points, grown.max_times, mask, context.stream);
    if (!is_ok(status)) {
      // A failed growth may have freed a buffer; sample() refuses until a reservation succeeds.
      state.reserved = false;
      state.capacity = EnvSampleCapacity{};
      return status;
    }
    state.capacity = grown;
    state.reserved = true;
    return success();
  }

  Status SeaModel::grid(EnvField field,
                        const GridSpec& grid_spec,
                        Epoch epoch,
                        double t_s,
                        TensorView out,
                        const ExecCtx& context) const noexcept {
    FieldLayout layout;
    Status status = field_layout(field, layout);
    if (!is_ok(status)) return status;
    status = check_context(context);
    if (!is_ok(status)) return status;
    if (grid_spec.nx <= 0 || grid_spec.ny <= 0)
      return invalid("ocean surface grid nx and ny must be > 0");
    if (!std::isfinite(grid_spec.origin[0]) || !std::isfinite(grid_spec.origin[1]) ||
        !std::isfinite(grid_spec.spacing[0]) || !std::isfinite(grid_spec.spacing[1]))
      return invalid("ocean surface grid origin and spacing must be finite");
    if (!device_tensor(out, DType::f32, 3, context.device) || out.shape[0] != grid_spec.ny ||
        out.shape[1] != grid_spec.nx || out.shape[2] != layout.components)
      return invalid("ocean surface grid out must be CUDA f32 [ny, nx, k] on the call device");
    double time_s = 0;
    status = elapsed_seconds(epoch, t_s, time_s);
    if (!is_ok(status)) return status;
    if (!std::isfinite(time_s)) return invalid("ocean surface grid time is nonfinite");

    DeviceScope scope;
    status = scope.enter(device_);
    if (!is_ok(status)) return status;
    const std::int64_t point_count = static_cast<std::int64_t>(grid_spec.nx) * grid_spec.ny;
    const auto count = static_cast<std::size_t>(point_count);
    if (layout.wind)
      return fill_wind(static_cast<float*>(out.data), point_count, wind_mps_, context.stream);

    // Growth: the surface's on-demand tile fields and per-point buffers, and the planes.
    SurfaceState& state = *state_;
    const std::uint32_t mask = surface_mask(layout.field);
    std::size_t total = saturating_sum(state.device_bytes(),
                                       state.surface.growth_bytes(point_count, 0, mask, false));
    if (layout.components > 1)
      total = saturating_sum(
          total,
          buffer_growth(count <= kMaxBytes / 3 ? layout.components * count : kMaxBytes,
                        sizeof(float),
                        state.planes.bytes()));
    if (total > max_device_bytes_)
      return failure(StatusCode::work_limit,
                     "ocean surface call would hold more device memory than max_device_bytes");

    // k = 1 goes straight to out; otherwise plane c of the state goes to column c of out.
    float* outputs[kSurfaceFieldCount] = {};
    if (layout.components == 1) {
      outputs[static_cast<int>(layout.surface[0])] = static_cast<float*>(out.data);
    } else {
      status = state.planes.reserve(layout.components * count * sizeof(float));
      if (!is_ok(status)) return status;
      for (int component = 0; component < layout.components; ++component)
        outputs[static_cast<int>(layout.surface[component])] =
            state.planes.as<float>() + component * count;
    }
    status = state.surface.evaluate_grid(grid_spec, time_s, mask, outputs, nullptr, context.stream);
    if (!is_ok(status) || layout.components == 1) return status;
    const std::size_t row_bytes = layout.components * sizeof(float);
    for (int component = 0; component < layout.components; ++component) {
      status = cuda_status(cudaMemcpy2DAsync(static_cast<float*>(out.data) + component,
                                             row_bytes,
                                             state.planes.as<float>() + component * count,
                                             sizeof(float),
                                             sizeof(float),
                                             count,
                                             cudaMemcpyDeviceToDevice,
                                             context.stream));
      if (!is_ok(status)) return status;
    }
    return success();
  }

  Status SeaModel::sample(std::uint32_t fields,
                          Epoch epoch,
                          const TensorView& points,
                          const TensorView& anchor,
                          const TensorView& times,
                          const TensorView& time_index,
                          const EnvSampleOptions& options,
                          TensorView out,
                          const ExecCtx& context) const noexcept {
    if (!provided_mask(fields))
      return invalid("ocean surface sample fields must be a nonzero mask of provided fields");
    Status status = check_context(context);
    if (!is_ok(status)) return status;
    // state_ is mutable: the call writes the reserved query buffers (calls are serialized).
    SurfaceState& state = *state_;
    if (!state.reserved) return invalid("ocean surface sample needs reserve_samples first");

    const int columns = column_count(fields);
    SampleShape shape;
    status = check_sample_views(fields,
                                points,
                                anchor,
                                times,
                                time_index,
                                options,
                                out,
                                columns,
                                state.capacity,
                                context.device,
                                shape);
    if (!is_ok(status)) return status;
    const std::int64_t point_count = shape.point_count;
    const std::int64_t time_count = shape.time_count;
    const double k_max_rad_m = options.k_max_rad_m;
    double epoch_offset_s = 0.0;
    status = epoch_offset_seconds(parameters_.epoch_gps_ns, epoch, epoch_offset_s);
    if (!is_ok(status) || point_count == 0) return status;

    DeviceScope scope;
    status = scope.enter(device_);
    if (!is_ok(status)) return status;

    // Each field's columns in ascending bit order; SeaSurface writes its fields in place.
    auto* const out_data = static_cast<float*>(out.data);
    float* outputs[kSurfaceFieldCount] = {};
    WindColumns wind{nullptr, columns, {wind_mps_[0], wind_mps_[1]}};
    int column = 0;
    for (const FieldLayout& layout : kFieldLayouts) {
      if ((fields & layout.field) == 0) continue;
      if (layout.wind)
        wind.columns = out_data + column;
      else
        for (int component = 0; component < layout.components; ++component)
          outputs[static_cast<int>(layout.surface[component])] = out_data + column + component;
      column += layout.components;
    }

    const SampleInputs inputs{static_cast<const float*>(points.data),
                              static_cast<const double*>(anchor.data),
                              static_cast<const double*>(times.data),
                              static_cast<const std::uint32_t*>(time_index.data),
                              point_count,
                              static_cast<std::int32_t>(time_count),
                              epoch_offset_s};
    status = form_sample_inputs(inputs,
                                wind,
                                state.times_s.as<double>(),
                                state.positions_xy_m.as<double>(),
                                context.stream);
    if (!is_ok(status)) return status;
    return state.surface.evaluate_points(state.positions_xy_m.as<double>(),
                                         point_count,
                                         state.times_s.as<double>(),
                                         static_cast<std::int32_t>(time_count),
                                         inputs.time_index,
                                         k_max_rad_m,
                                         surface_mask(fields),
                                         outputs,
                                         columns,
                                         nullptr,
                                         context.stream);
  }

  Status SeaModel::spectral_moments(const SpectralBand& band,
                                    TensorView out,
                                    const ExecCtx& context) const noexcept {
    Status status = check_moment_arguments(band, out, context.device);
    if (!is_ok(status)) return status;

    DeviceScope scope;
    status = scope.enter(context.device);
    if (!is_ok(status)) return status;
    return launch_spectral_moments(moment_spectrum_,
                                   band.k_lo_rad_m,
                                   band.k_hi_rad_m,
                                   static_cast<double*>(out.data),
                                   context.stream);
  }
}  // namespace curf::ocean_surface
