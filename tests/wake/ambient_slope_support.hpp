// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Helpers for the ambient-slope checks of the wake, beside the helpers of the model and Kelvin
// checks (fakes.hpp, wake_support.hpp, kelvin_support.hpp), which are reused unchanged:
// - the columns of a field mask with kEnvAmbientSlope (k = 2) and sample() with an explicit
//   column count;
// - AmbientLayer: an IEnvironmentModel and IEnvironmentLayer over a base sea that provides
//   kEnvAmbientSlope as half the base's slope and kEnvSlope as the base's slope plus a constant,
//   so its ambient slope differs from its slope at every point (a stacked layer);
// - StrictSea: a forwarding wrapper of a sea that refuses to sample a field it was not asked to
//   reserve, and records what it was asked for;
// - the scene: the ocean sea of the model checks, the parabolic Wigley at Fn 0.3 and its Kelvin
//   cut points (kelvin_cuts).
// Expected values never come from the wake plug-in: every reference is the base model's own
// output for the same call.

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "ambient_layer.hpp"
#include "kelvin_support.hpp"

namespace wake_ambient_slope {

  using namespace wake_kelvin;

  // ---- Columns with kEnvAmbientSlope ----

  inline int components(std::uint32_t bit) {
    return bit == curf::kEnvAmbientSlope ? 2 : wake_test::field_components(bit);
  }

  inline int columns_of(std::uint32_t mask) {
    int columns = 0;
    for (const std::uint32_t bit : mask_bits(mask)) columns += components(bit);
    return columns;
  }

  // The first column of `bit` inside `mask` (ascending bit order), or -1.
  inline int first_column(std::uint32_t mask, std::uint32_t bit) {
    int c = 0;
    for (const std::uint32_t b : mask_bits(mask)) {
      if (b == bit) return c;
      c += components(b);
    }
    return -1;
  }

  // ---- sample() with an explicit column count ----

  // sample() of `mask` at the plan's points and times (epoch kCollectionEpochNs), out f32
  // [N, columns] (columns < 0: columns_of(mask)), poisoned before the call and copied to host.
  inline curf::Status sample_with_columns(CheckLog& log,
                                          const curf::IEnvironmentModel& model,
                                          support::ModelRuntime& runtime,
                                          std::uint32_t mask,
                                          const SamplePlan& plan,
                                          double k_max,
                                          std::vector<float>& host,
                                          int columns = -1) {
    if (columns < 0) columns = columns_of(mask);
    Query query;
    const double ax = plan.anchor ? (*plan.anchor)[0] : std::round(plan.points.at(0)[0]);
    const double ay = plan.anchor ? (*plan.anchor)[1] : std::round(plan.points.at(0)[1]);
    query.points.anchor = {ax, ay, 0.0};
    for (const auto& p : plan.points)
      query.points.points.push_back(
          {static_cast<float>(p[0] - ax), static_cast<float>(p[1] - ay), 0.0F});
    for (const double t : plan.table_s) query.table.times_s.push_back(t);
    query.table.index = plan.index;
    support::DeviceQuery device;
    if (!device.upload_table(log, query.points, query.table, runtime.stream()))
      return curf::failure(curf::StatusCode::internal, "upload");
    const std::size_t count = plan.points.size() * static_cast<std::size_t>(columns);
    support::DeviceArray<float> output;
    if (!output.allocate(log, std::max<std::size_t>(1, count)) ||
        !support::cuda_ok(log,
                          "poison the output",
                          cudaMemsetAsync(output.data(),
                                          0xA5,
                                          std::max<std::size_t>(1, count) * 4,
                                          runtime.stream())))
      return curf::failure(curf::StatusCode::internal, "allocate");
    curf::EnvSampleOptions options;
    options.k_max_rad_m = k_max;
    const curf::Status status = model.sample(
        mask,
        curf::Epoch{kCollectionEpochNs},
        device.points_view(),
        device.anchor_view(),
        device.times_view(),
        device.index_view(),
        options,
        support::device_view(output.data(), curf::DType::f32, {device.point_count, columns}),
        runtime.context());
    if (!curf::is_ok(status)) return status;
    if (!support::download(log, output, count, runtime.stream(), host))
      return curf::failure(curf::StatusCode::internal, "download");
    return status;
  }

  // grid() of one field with k columns, f32 [ny, nx, k], copied to host.
  inline bool grid_of(CheckLog& log,
                      const curf::IEnvironmentModel& model,
                      support::ModelRuntime& runtime,
                      curf::EnvField field,
                      const curf::GridSpec& spec,
                      double t_s,
                      std::vector<float>& host) {
    support::EnvironmentField env{field,
                                  field == curf::kEnvAmbientSlope ? "ambient slope" : "field",
                                  components(field),
                                  {}};
    return support::model_grid(log,
                               model,
                               runtime,
                               env,
                               spec,
                               curf::Epoch{kCollectionEpochNs},
                               t_s,
                               host);
  }

  // ---- Row comparisons ----

  // A plan row the contract makes all-NaN (its time index is outside the table).
  inline bool contract_nan_row(const SamplePlan& plan, std::size_t row) {
    return plan.index[row] >= plan.table_s.size();
  }

  struct ColumnMatch {
    std::int64_t valid_rows = 0;
    std::int64_t differing_rows = 0;  // valid rows whose k values differ in bytes
    std::int64_t nan_rows = 0;        // contract-NaN rows
    std::int64_t non_nan_rows = 0;    // contract-NaN rows with a non-NaN value in a's columns
  };

  // Compares k columns of table a (from column a_first of a_columns) with k columns of table b,
  // row by row, in bytes on the valid rows; on contract-NaN rows only a's NaN is checked.
  inline ColumnMatch match_columns(const SamplePlan& plan,
                                   const std::vector<float>& a,
                                   int a_columns,
                                   int a_first,
                                   const std::vector<float>& b,
                                   int b_columns,
                                   int b_first,
                                   int k) {
    ColumnMatch m;
    for (std::size_t row = 0; row < plan.points.size(); ++row) {
      const float* pa = &a[row * a_columns + a_first];
      const float* pb = &b[row * b_columns + b_first];
      if (contract_nan_row(plan, row)) {
        ++m.nan_rows;
        bool all_nan = true;
        for (int c = 0; c < k; ++c) all_nan = all_nan && std::isnan(pa[c]);
        m.non_nan_rows += all_nan ? 0 : 1;
        continue;
      }
      ++m.valid_rows;
      m.differing_rows +=
          std::memcmp(pa, pb, static_cast<std::size_t>(k) * sizeof(float)) != 0 ? 1 : 0;
    }
    return m;
  }

  // Rows where every one of the k compared values differs (valid rows only), and the largest
  // absolute difference.
  struct Separation {
    std::int64_t valid_rows = 0;
    std::int64_t separated_rows = 0;  // every component differs
    std::int64_t differing_rows = 0;  // at least one component differs
    double max_abs = 0.0;
  };

  inline Separation separation(const SamplePlan& plan,
                               const std::vector<float>& a,
                               int a_columns,
                               int a_first,
                               const std::vector<float>& b,
                               int b_columns,
                               int b_first,
                               int k) {
    Separation s;
    for (std::size_t row = 0; row < plan.points.size(); ++row) {
      if (contract_nan_row(plan, row)) continue;
      ++s.valid_rows;
      int differ = 0;
      for (int c = 0; c < k; ++c) {
        const double x = a[row * a_columns + a_first + c], y = b[row * b_columns + b_first + c];
        if (x != y) ++differ;
        s.max_abs = std::max(s.max_abs, std::abs(x - y));
      }
      s.separated_rows += differ == k ? 1 : 0;
      s.differing_rows += differ > 0 ? 1 : 0;
    }
    return s;
  }

  // ---- AmbientLayer: a stacked layer whose ambient slope is not its slope ----

  class AmbientLayer final : public curf::IEnvironmentModel,
                             public curf::IEnvironmentLayer,
                             public curf::ISeaCurrent {
   public:
    // kEnvSlope = base slope + (kOffsetX, kOffsetY); kEnvAmbientSlope = 0.5 * base slope.
    static constexpr float kOffsetX = 0.015625F;    // 2^-6
    static constexpr float kOffsetY = -0.0078125F;  // -2^-7

    explicit AmbientLayer(curf::IEnvironmentModel* base) : base_(base) {}
    ~AmbientLayer() override {
      if (scratch_ != nullptr) cudaFree(scratch_);
    }
    AmbientLayer(const AmbientLayer&) = delete;
    AmbientLayer& operator=(const AmbientLayer&) = delete;

    curf::ModelInfo info() const noexcept override {
      return {"wake_ambient_slope.ambient_layer",
              "IEnvironmentModel",
              1,
              0,
              fields(),
              curf::ReusePolicy::immutable_model};
    }
    curf::Status prepare(const curf::RunContext&) noexcept override {
      return curf::success();  // the test prepares the base
    }
    const curf::IEnvironmentModel* base_environment() const noexcept override { return base_; }
    void surface_current_mps(double* out_mps) const noexcept override {
      out_mps[0] = out_mps[1] = 0.0;
      if (const auto* current = dynamic_cast<const curf::ISeaCurrent*>(base_))
        current->surface_current_mps(out_mps);
    }

    std::uint32_t fields() const noexcept override {
      const std::uint32_t base = base_->fields();
      return (base & curf::kEnvSlope) != 0 ? base | curf::kEnvAmbientSlope : base;
    }

    curf::Status reserve_samples(const curf::EnvSampleCapacity& capacity,
                                 const curf::ExecCtx& context) noexcept override {
      if ((capacity.fields & ~fields()) != 0)
        return curf::failure(curf::StatusCode::invalid_argument, "ambient layer: capacity fields");
      curf::EnvSampleCapacity inner = capacity;
      inner.fields = base_mask(capacity.fields);
      const curf::Status status = base_->reserve_samples(inner, context);
      if (!curf::is_ok(status)) return status;
      const std::size_t floats =
          static_cast<std::size_t>(std::max<std::int64_t>(capacity.max_points, 1)) * 32;
      if (floats > scratch_floats_) {
        if (scratch_ != nullptr) cudaFree(scratch_);
        scratch_ = nullptr;
        scratch_floats_ = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&scratch_), floats * sizeof(float)) != cudaSuccess)
          return curf::failure(curf::StatusCode::cuda_error, "ambient layer: scratch");
        scratch_floats_ = floats;
      }
      return curf::success();
    }

    curf::Status sample(std::uint32_t mask,
                        curf::Epoch epoch,
                        const curf::TensorView& points,
                        const curf::TensorView& anchor,
                        const curf::TensorView& times,
                        const curf::TensorView& time_index,
                        const curf::EnvSampleOptions& options,
                        curf::TensorView out,
                        const curf::ExecCtx& context) const noexcept override {
      if (mask == 0 || (mask & ~fields()) != 0)
        return curf::failure(curf::StatusCode::invalid_argument, "ambient layer: fields");
      if ((mask & (curf::kEnvSlope | curf::kEnvAmbientSlope)) == 0)
        return base_->sample(mask, epoch, points, anchor, times, time_index, options, out, context);
      const std::int64_t n = points.rank == 2 ? points.shape[0] : 0;
      const int columns = columns_of(mask);
      if (out.rank != 2 || out.shape[0] != n || out.shape[1] != columns)
        return curf::failure(curf::StatusCode::invalid_argument, "ambient layer: out shape");
      if (n == 0) return curf::success();
      const std::uint32_t inner = base_mask(mask);
      const int inner_columns = columns_of(inner);
      if (static_cast<std::size_t>(n) * inner_columns > scratch_floats_)
        return curf::failure(curf::StatusCode::work_limit, "ambient layer: not reserved");
      curf::TensorView rows = out;
      rows.data = scratch_;
      rows.shape[1] = inner_columns;
      const curf::Status status =
          base_->sample(inner, epoch, points, anchor, times, time_index, options, rows, context);
      if (!curf::is_ok(status)) return status;
      ColumnPlan plan;
      plan.columns = 0;
      for (const std::uint32_t bit : mask_bits(mask)) {
        const bool ambient = bit == curf::kEnvAmbientSlope;
        const int source =
            first_column(inner, ambient ? static_cast<std::uint32_t>(curf::kEnvSlope) : bit);
        for (int k = 0; k < components(bit); ++k) {
          plan.source[plan.columns] = source + k;
          plan.rule[plan.columns] = ambient ? kHalf : bit == curf::kEnvSlope ? kAdd : kCopy;
          plan.add[plan.columns] = k == 0 ? kOffsetX : kOffsetY;
          ++plan.columns;
        }
      }
      return to_status(compose_columns(static_cast<float*>(out.data),
                                       scratch_,
                                       inner_columns,
                                       n,
                                       plan,
                                       context.stream));
    }

    curf::Status grid(curf::EnvField field,
                      const curf::GridSpec& spec,
                      curf::Epoch epoch,
                      double t_s,
                      curf::TensorView out,
                      const curf::ExecCtx& context) const noexcept override {
      if (field != curf::kEnvAmbientSlope && field != curf::kEnvSlope)
        return base_->grid(field, spec, epoch, t_s, out, context);
      if ((fields() & field) == 0)
        return curf::failure(curf::StatusCode::invalid_argument, "ambient layer: grid field");
      const curf::Status status = base_->grid(curf::kEnvSlope, spec, epoch, t_s, out, context);
      if (!curf::is_ok(status)) return status;
      ColumnPlan plan;
      plan.columns = 2;
      for (int k = 0; k < 2; ++k) {
        plan.source[k] = k;
        plan.rule[k] = field == curf::kEnvAmbientSlope ? kHalf : kAdd;
        plan.add[k] = k == 0 ? kOffsetX : kOffsetY;
      }
      float* data = static_cast<float*>(out.data);
      return to_status(compose_columns(data,
                                       data,
                                       2,
                                       static_cast<std::int64_t>(spec.nx) * spec.ny,
                                       plan,
                                       context.stream));
    }

    curf::Status spectral_moments(const curf::SpectralBand& band,
                                  curf::TensorView out,
                                  const curf::ExecCtx& context) const noexcept override {
      return base_->spectral_moments(band, out, context);
    }

   private:
    // The base's fields of a mask: the ambient slope comes from the base's slope.
    static std::uint32_t base_mask(std::uint32_t mask) {
      return (mask & curf::kEnvAmbientSlope) != 0
                 ? (mask & ~curf::kEnvAmbientSlope) | curf::kEnvSlope
                 : mask;
    }
    static curf::Status to_status(cudaError_t error) {
      return error == cudaSuccess
                 ? curf::success()
                 : curf::failure(curf::StatusCode::cuda_error, "ambient layer: compose");
    }

    curf::IEnvironmentModel* base_;
    float* scratch_ = nullptr;
    std::size_t scratch_floats_ = 0;
  };

  // ---- StrictSea: refuses to sample what it was not asked to reserve ----

  class StrictSea final : public curf::IEnvironmentModel, public curf::ISeaCurrent {
   public:
    explicit StrictSea(curf::IEnvironmentModel* base) : base_(base) {}

    curf::ModelInfo info() const noexcept override {
      return {"wake_ambient_slope.strict_sea",
              "IEnvironmentModel",
              1,
              0,
              fields(),
              curf::ReusePolicy::immutable_model};
    }
    curf::Status prepare(const curf::RunContext&) noexcept override { return curf::success(); }
    void surface_current_mps(double* out_mps) const noexcept override {
      out_mps[0] = out_mps[1] = 0.0;
      if (const auto* current = dynamic_cast<const curf::ISeaCurrent*>(base_))
        current->surface_current_mps(out_mps);
    }
    std::uint32_t fields() const noexcept override { return base_->fields(); }
    curf::Status reserve_samples(const curf::EnvSampleCapacity& capacity,
                                 const curf::ExecCtx& context) noexcept override {
      const curf::Status status = base_->reserve_samples(capacity, context);
      if (curf::is_ok(status)) reserved_ |= capacity.fields;
      return status;
    }
    curf::Status sample(std::uint32_t mask,
                        curf::Epoch epoch,
                        const curf::TensorView& points,
                        const curf::TensorView& anchor,
                        const curf::TensorView& times,
                        const curf::TensorView& time_index,
                        const curf::EnvSampleOptions& options,
                        curf::TensorView out,
                        const curf::ExecCtx& context) const noexcept override {
      sampled_ |= mask;
      if ((mask & ~reserved_) != 0)
        return curf::failure(curf::StatusCode::invalid_argument,
                             "strict sea: a field that was not reserved");
      return base_->sample(mask, epoch, points, anchor, times, time_index, options, out, context);
    }
    curf::Status grid(curf::EnvField field,
                      const curf::GridSpec& spec,
                      curf::Epoch epoch,
                      double t_s,
                      curf::TensorView out,
                      const curf::ExecCtx& context) const noexcept override {
      return base_->grid(field, spec, epoch, t_s, out, context);
    }
    curf::Status spectral_moments(const curf::SpectralBand& band,
                                  curf::TensorView out,
                                  const curf::ExecCtx& context) const noexcept override {
      return base_->spectral_moments(band, out, context);
    }
    std::uint32_t reserved() const { return reserved_; }
    std::uint32_t sampled() const { return sampled_; }

   private:
    curf::IEnvironmentModel* base_;
    std::uint32_t reserved_ = 0;
    mutable std::uint32_t sampled_ = 0;
  };

  // ---- The scene ----

  // The base sea of the model checks (model_test.cpp, kelvin_execution_test.cpp with_sea): choppy,
  // current (0.25, -0.125) m/s, wind 8 m/s, so its slope is nonzero everywhere.
  inline std::string ocean_sea_yaml() {
    return "epoch_gps_ns: 1300000000000000000\nseed: 7\nsea_state: 3\ndirection_deg: 30.0\n"
           "current_mps: [0.25, -0.125]\nchoppiness: 1.0\nmean_level_m: 0.0\n"
           "overrides: {wind_speed_mps: 8.0}\n"
           "region: {center_m: [0.0, 0.0], extent_m: [64.0, 64.0], spacing_m: 1.0}\n"
           "cascade: []\nsecond_order: {enabled: false, rank: 8}\n";
  }

  inline constexpr std::array<double, 2> kCurrent{0.25, -0.125};
  inline constexpr std::int64_t kW100 = 111;
  inline constexpr double kSampleTime = 2.0;  // s since kCollectionEpochNs
  inline const std::vector<double> kPulses{0.0, 2.0, 4.0};

  inline double speed_of(double Fn, double L) { return Fn * std::sqrt(kG * L); }

  struct Ship {
    std::unique_ptr<PathKinematics> path;
    std::unique_ptr<TestMesh> mesh;
  };

  // The parabolic Wigley, L 100 m, at Fn 0.3 heading +x from the origin at t = 0, through water
  // moving with the sea's current (a 128 x 16 mesh: the Kelvin source is set by the
  // discretization rule, not by the mesh rows).
  inline Ship wigley_ship() {
    const Wigley hull = Wigley::parabolic(100.0);
    Ship ship;
    ship.path = std::make_unique<PathKinematics>(
        static_cast<std::uint64_t>(kW100),
        straight_path(speed_of(0.3, hull.L), 0.0, {0.0, 0.0}, kCurrent));
    ship.mesh = std::make_unique<TestMesh>(kW100, ship.path.get(), wigley_mesh(hull, 128, 16, 5.0));
    return ship;
  }

  // The Kelvin parameters of the ambient-slope checks: cap pi/8, a 60 s history, thin-ship scale 1.
  // Kelvin off: every component off and no Kelvin key.
  inline KelvinParams kelvin_params(bool kelvin = true) {
    KelvinParams params;
    params.kelvin = kelvin;
    if (!kelvin) {
      params.kelvin_amplitude_scale.reset();
      return params;
    }
    params.kelvin_k_max_rad_m = kPi / 8.0;
    params.kelvin_history_s = 60.0;
    return params;
  }

  // The Kelvin cuts of L = 100 m at 4 m about the ship at kSampleTime, at two table times (2 s and
  // 4 s, alternating rows) and, in row 0, a time index outside the table (a contract-NaN row).
  // One fixed anchor, so every call sees the same FP64 positions.
  inline SamplePlan kelvin_plan(const Ship& ship) {
    const auto origin = ship.path->position(kSampleTime);
    SamplePlan plan;
    for (const Cut& cut : kelvin_cuts(100.0, 4.0))
      for (std::size_t i = 0; i < cut.X.size(); ++i)
        plan.points.push_back(to_scene(origin, 0.0, cut.X[i], cut.y[i]));
    plan.table_s = {kSampleTime, 2.0 * kSampleTime};
    plan.index.resize(plan.points.size());
    for (std::size_t i = 0; i < plan.points.size(); ++i)
      plan.index[i] = static_cast<std::uint32_t>(i % 2);
    plan.index[0] = 2;
    plan.anchor = std::array<double, 2>{std::round(origin[0]), std::round(origin[1])};
    return plan;
  }

  // The scenario of every ambient-slope wake check: both plug-ins, the runtime, the ocean sea
  // prepared, leased and reserved for `points` points at 4 times with all its fields.
  struct Fixture {
    Scenario scenario;
    support::CreatedModel ocean;
    curf::IEnvironmentModel* sea = nullptr;

    bool start(CheckLog& log,
               const std::string& ocean_plugin,
               const std::string& wake_plugin,
               std::int64_t points) {
      if (!scenario.start(log, ocean_plugin, wake_plugin) ||
          !create(log, scenario.plugins, kOceanSea, ocean_sea_yaml(), ocean))
        return false;
      sea = ocean.environment();
      return log.is_true("the base sea is an IEnvironmentModel", sea != nullptr) &&
             log.status_ok("prepare the sea",
                           sea->prepare(scenario.context.run(scenario.runtime))) &&
             scenario.runtime.lease_workspace(log, *sea) &&
             support::reserve_samples(log, *sea, scenario.runtime, {points + 8, 4, sea->fields()});
    }
  };

  // Create, bind, prepare, lease and reserve a wake with `capacity_fields` (KelvinParams YAML).
  inline bool ready_wake(CheckLog& log,
                         Fixture& fixture,
                         Wake& wake,
                         const KelvinParams& params,
                         curf::IModel* sea,
                         const std::vector<curf::IModel*>& vessels,
                         curf::IModel* timeline,
                         const Region& region,
                         std::int64_t points,
                         std::uint32_t capacity_fields,
                         const std::string& what) {
    Scenario& s = fixture.scenario;
    if (!wake.create_yaml(log, s.plugins, kelvin_yaml(params, vessels)) ||
        !log.status_ok(what + ": bind", wake.bind(s.plugins, sea, vessels, timeline)) ||
        !log.status_ok(what + ": prepare", wake.environment->prepare(s.context.run(s.runtime))) ||
        !s.runtime.lease_workspace(log, *wake.environment))
      return false;
    const auto capacity = capacity_box(points + 8,
                                       4,
                                       capacity_fields,
                                       region.min_x,
                                       region.min_y,
                                       region.max_x,
                                       region.max_y);
    return log.status_ok(what + ": reserve_samples",
                         wake.environment->reserve_samples(capacity, s.runtime.context())) &&
           support::cuda_ok(log, what + ": synchronize", cudaStreamSynchronize(s.runtime.stream()));
  }

}  // namespace wake_ambient_slope
