// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Harness of the ambient-slope sea-clutter checks (ambient_slope_mechanism_test.cu), beside the
// mechanism and elasticity-table harnesses (mechanism_support.hpp, wake_film_support.hpp), which
// are reused unchanged:
//   - AmbientSea: a TestSea that may also provide kEnvAmbientSlope (and the wake fields at
//     constant values), with its slope and its ambient slope each built from the TestSea's slope,
//     a per-patch table and a constant, so a check states exactly which slope the breakers see;
//   - the breaking fraction q of a TestSea from the test's own sigma0 tables (as the
//     foam_breakers check of wake_film_mechanism_test.cu);
//   - breaker presence per pool entry of one row, and the inverse normal CDF for the quantile
//     slope field of the mean-fraction check.
// Expected values come from the placement rule (p = min(1, q f / (sigma_w / sqrt(2 pi)))) and
// binomial statistics, never from the mechanism.

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "mechanism_support.hpp"
#include "wake_film_support.hpp"

namespace sea_clutter_test::ambient_slope {

  using namespace sea_clutter_test::mechanism;
  namespace sc = curf::sea_clutter;

  inline constexpr std::uint32_t kAmbientSlope = curf::kEnvAmbientSlope;
  inline constexpr std::uint32_t kWakeBits =
      curf::kEnvFilmElasticity | curf::kEnvBubbleFraction | curf::kEnvFoamCoverage;

  // ---- Columns with the wake bits and kEnvAmbientSlope (EnvField bit order) ----

  inline int env_columns(std::uint32_t mask) {
    int columns = field_columns(mask & kAllFields);
    for (std::uint32_t bit = curf::kEnvFilmElasticity; bit <= curf::kEnvFoamCoverage; bit <<= 1)
      if (mask & bit) ++columns;
    if (mask & kAmbientSlope) columns += 2;
    return columns;
  }

  // The first column of a base field inside a mask of base fields.
  inline int base_column(std::uint32_t mask, std::uint32_t bit) {
    return field_columns(mask & kAllFields & (bit - 1u));
  }

  // ---- AmbientSea ----

  // The per-patch table: the mechanism's cell-centered grid (origin + (i + 1/2) d).
  struct PatchTable {
    double first_x = 0.0, first_y = 0.0, spacing = 1.0;
    int nx = 0, ny = 0;
    std::vector<float> values;  // [patch][2], patch = iy nx + ix
  };

  // What the sea provides beyond the TestSea, and how its two slopes are built from the TestSea's
  // slope s, the table value g(patch) and constants (each term only when switched on, so a slope
  // with nothing switched on is the TestSea's, bit for bit):
  //   kEnvSlope        = s (+ g) (+ foreign)
  //   kEnvAmbientSlope = (s if ambient_copy, else 0) (+ g) (+ constant)
  struct AmbientSettings {
    std::uint32_t provide = 0;  // a subset of kWakeBits | kEnvAmbientSlope
    float film = 0.0F, bubbles = 0.0F, foam = 0.0F;
    bool total_table = false, total_foreign = false;
    float foreign[2] = {0.0F, 0.0F};
    bool ambient_copy = false, ambient_table = false, ambient_constant = false;
    float constant[2] = {0.0F, 0.0F};
  };

  enum ColumnKind : int { kCopy, kTotalX, kTotalY, kFilm, kBubbles, kFoam, kAmbientX, kAmbientY };
  inline constexpr int kMaxColumns = 24;

  struct AmbientArgs {
    int columns;
    int kind[kMaxColumns];
    int source[kMaxColumns];  // scratch column (kCopy, kTotal*, kAmbient* with a slope)
    int base_columns;
    AmbientSettings settings;
    const float* table;  // [patch][2] or null
    double first_x, first_y, spacing;
    int nx, ny;
  };

  __global__ void ambient_sea_kernel(AmbientArgs a,
                                     const float* base,
                                     const float* points,
                                     const double* anchor,
                                     std::int64_t n,
                                     float* out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g[2] = {0.0F, 0.0F};
    if (a.table != nullptr) {
      const double x = anchor[0] + points[3 * i];
      const double y = anchor[1] + points[3 * i + 1];
      const int ix = static_cast<int>(
          min(max(llround((x - a.first_x) / a.spacing), 0LL), static_cast<long long>(a.nx - 1)));
      const int iy = static_cast<int>(
          min(max(llround((y - a.first_y) / a.spacing), 0LL), static_cast<long long>(a.ny - 1)));
      const std::int64_t patch = static_cast<std::int64_t>(iy) * a.nx + ix;
      g[0] = a.table[2 * patch];
      g[1] = a.table[2 * patch + 1];
    }
    const AmbientSettings& s = a.settings;
    const float* row = base + i * a.base_columns;
    float* target = out + i * a.columns;
    for (int c = 0; c < a.columns; ++c) {
      const int axis = (a.kind[c] == kTotalY || a.kind[c] == kAmbientY) ? 1 : 0;
      float v = 0.0F;
      switch (a.kind[c]) {
        case kCopy:
          v = row[a.source[c]];
          break;
        case kTotalX:
        case kTotalY:
          v = row[a.source[c]];
          if (s.total_table) v = v + g[axis];
          if (s.total_foreign) v = v + s.foreign[axis];
          break;
        case kAmbientX:
        case kAmbientY:
          v = s.ambient_copy ? row[a.source[c]] : 0.0F;
          if (s.ambient_table) v = s.ambient_copy ? v + g[axis] : g[axis];
          if (s.ambient_constant) v = v + s.constant[axis];
          break;
        case kFilm:
          v = s.film;
          break;
        case kBubbles:
          v = s.bubbles;
          break;
        default:
          v = s.foam;
          break;
      }
      target[c] = v;
    }
  }

  class AmbientSea final : public curf::IEnvironmentModel {
   public:
    AmbientSea(TestSea& base, const AmbientSettings& settings, PatchTable table = {})
        : base_(base), settings_(settings), table_(std::move(table)) {}

    // Uploads the patch table (when there is one); call before binding.
    bool upload(CheckLog& log, cudaStream_t stream) {
      return table_.values.empty() ||
             (table_device_.upload(log, table_.values, stream) &&
              cuda_ok(log, "synchronize the table", cudaStreamSynchronize(stream)));
    }

    curf::ModelInfo info() const noexcept override {
      return {"test.sea_clutter.ambient_sea",
              "IEnvironmentModel",
              1,
              0,
              0,
              curf::ReusePolicy::immutable_model};
    }
    curf::Status prepare(const curf::RunContext& run) noexcept override {
      return base_.prepare(run);
    }
    std::uint32_t fields() const noexcept override { return base_.fields() | settings_.provide; }

    curf::Status reserve_samples(const curf::EnvSampleCapacity& capacity,
                                 const curf::ExecCtx& ctx) noexcept override {
      requested_ |= capacity.fields;
      if (capacity.fields & ~fields())
        return curf::failure(curf::StatusCode::invalid_argument, "ambient sea capacity");
      curf::EnvSampleCapacity inner = capacity;
      inner.fields = inner_mask(capacity.fields);
      if (inner.fields == 0) inner.fields = curf::kEnvElevation;
      const curf::Status status = base_.reserve_samples(inner, ctx);
      if (!curf::is_ok(status)) return status;
      const std::size_t floats =
          static_cast<std::size_t>(std::max<std::int64_t>(capacity.max_points, 1)) * 16;
      if (floats > scratch_floats_) {
        if (scratch_ != nullptr) cudaFree(scratch_);
        scratch_ = nullptr;
        scratch_floats_ = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&scratch_), floats * sizeof(float)) != cudaSuccess)
          return curf::failure(curf::StatusCode::cuda_error, "ambient sea scratch");
        scratch_floats_ = floats;
      }
      return curf::success();
    }

    curf::Status sample(std::uint32_t fields,
                        curf::Epoch epoch,
                        const curf::TensorView& points,
                        const curf::TensorView& anchor,
                        const curf::TensorView& times,
                        const curf::TensorView& time_index,
                        const curf::EnvSampleOptions& options,
                        curf::TensorView out,
                        const curf::ExecCtx& ctx) const noexcept override {
      requested_ |= fields;
      if (fields == 0 || (fields & ~this->fields()))
        return curf::failure(curf::StatusCode::invalid_argument, "ambient sea fields");
      const bool modified_slope =
          (fields & curf::kEnvSlope) && (settings_.total_table || settings_.total_foreign);
      if ((fields & (kWakeBits | kAmbientSlope)) == 0 && !modified_slope)
        return base_.sample(fields, epoch, points, anchor, times, time_index, options, out, ctx);
      const std::int64_t n = points.shape[0];
      const int columns = env_columns(fields);
      if (out.rank != 2 || out.shape[0] != n || out.shape[1] != columns || columns > kMaxColumns)
        return curf::failure(curf::StatusCode::invalid_argument, "ambient sea out shape");
      if (n == 0) return curf::success();
      const std::uint32_t inner = inner_mask(fields);
      const int base_columns = field_columns(inner);
      if (static_cast<std::size_t>(n) * std::max(base_columns, 1) > scratch_floats_)
        return curf::failure(curf::StatusCode::work_limit, "ambient sea capacity");
      if (inner != 0) {
        const curf::Status status =
            base_.sample(inner,
                         epoch,
                         points,
                         anchor,
                         times,
                         time_index,
                         options,
                         view(scratch_, curf::DType::f32, curf::Device::cuda, {n, base_columns}),
                         ctx);
        if (!curf::is_ok(status)) return status;
      }
      AmbientArgs args{};
      args.columns = 0;
      args.base_columns = std::max(base_columns, 1);
      args.settings = settings_;
      args.table = table_.values.empty() ? nullptr : table_device_.data();
      args.first_x = table_.first_x;
      args.first_y = table_.first_y;
      args.spacing = table_.spacing;
      args.nx = table_.nx;
      args.ny = table_.ny;
      const auto push = [&](int kind, int source) {
        args.kind[args.columns] = kind;
        args.source[args.columns] = source;
        ++args.columns;
      };
      const std::pair<std::uint32_t, int> base_bits[] = {{curf::kEnvElevation, 1},
                                                         {curf::kEnvSlope, 2},
                                                         {curf::kEnvOrbitalVelocity, 3},
                                                         {curf::kEnvWindVelocity, 2},
                                                         {curf::kEnvDisplacement, 2},
                                                         {curf::kEnvJacobian, 1},
                                                         {curf::kEnvVelocityDivergence, 1}};
      for (const auto& [bit, count] : base_bits) {
        if (!(fields & bit)) continue;
        const int first = base_column(inner, bit);
        for (int k = 0; k < count; ++k)
          push(bit == curf::kEnvSlope ? (k == 0 ? kTotalX : kTotalY) : kCopy, first + k);
      }
      if (fields & curf::kEnvFilmElasticity) push(kFilm, 0);
      if (fields & curf::kEnvBubbleFraction) push(kBubbles, 0);
      if (fields & curf::kEnvFoamCoverage) push(kFoam, 0);
      if (fields & kAmbientSlope) {
        const int slope = base_column(inner, curf::kEnvSlope);
        push(kAmbientX, slope);
        push(kAmbientY, slope + 1);
      }
      ambient_sea_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, ctx.stream>>>(
          args,
          scratch_,
          static_cast<const float*>(points.data),
          static_cast<const double*>(anchor.data),
          n,
          static_cast<float*>(out.data));
      return cudaGetLastError() == cudaSuccess
                 ? curf::success()
                 : curf::failure(curf::StatusCode::cuda_error, "ambient sea kernel");
    }
    curf::Status grid(curf::EnvField,
                      const curf::GridSpec&,
                      curf::Epoch,
                      double,
                      curf::TensorView,
                      const curf::ExecCtx&) const noexcept override {
      return curf::failure(curf::StatusCode::not_supported, "ambient sea has no grid");
    }
    curf::Status spectral_moments(const curf::SpectralBand& band,
                                  curf::TensorView out,
                                  const curf::ExecCtx& ctx) const noexcept override {
      return base_.spectral_moments(band, out, ctx);
    }
    ~AmbientSea() override {
      if (scratch_ != nullptr) cudaFree(scratch_);
    }
    std::uint32_t requested() const { return requested_; }

   private:
    // The TestSea's fields of a request: its own, plus its slope for the ambient slope (the
    // kernel reads the slope column when the ambient slope copies it).
    std::uint32_t inner_mask(std::uint32_t fields) const {
      std::uint32_t inner = fields & base_.fields();
      if (fields & kAmbientSlope) inner |= curf::kEnvSlope;
      return inner;
    }

    TestSea& base_;
    AmbientSettings settings_;
    PatchTable table_;
    DeviceBuffer<float> table_device_;
    float* scratch_ = nullptr;
    std::size_t scratch_floats_ = 0;
    mutable std::uint32_t requested_ = 0;
  };

  // ---- The breaking fraction q of a TestSea (as wake_film_mechanism_test.cu foam_breakers) ----

  // The test's own tables for the mechanism's sea (its frequency, the sea's U10, cut_k = pi /
  // spacing, join_k = 2 pi, the sea's band moments; elasticity nodes {0, E_hi}), probed at a flat
  // patch: q = breaking_fraction(view) at E = 0.
  inline bool breaking_fraction(CheckLog& log,
                                const TestSea& sea,
                                double hz,
                                double spacing,
                                double theta,
                                double phi,
                                cudaStream_t stream,
                                double& q) {
    const double cut = mref::kPi / spacing;
    const std::array<double, 6> intermediate = sea.moments(cut, 2.0 * mref::kPi);
    const std::array<double, 6> resolved = sea.moments(0.0, cut);
    std::array<double, 12> host{};
    std::copy(intermediate.begin(), intermediate.end(), host.begin());
    std::copy(resolved.begin(), resolved.end(), host.begin() + 6);
    wake_film::Build tables;
    if (!wake_film::cuda_ok(log,
                            "allocate",
                            cudaMalloc(reinterpret_cast<void**>(&tables.moments), sizeof(host))) ||
        !wake_film::cuda_ok(log,
                            "upload",
                            cudaMemcpyAsync(tables.moments,
                                            host.data(),
                                            sizeof(host),
                                            cudaMemcpyHostToDevice,
                                            stream)))
      return false;
    const std::vector<double> nodes = {0.0, curf::sea_surface::film_modulus_cap_n_m()};
    sc::Sigma0Inputs inputs;
    inputs.frequency_hz = hz;
    inputs.wind_speed_mps = static_cast<float>(sea.wave().wind_mps);
    inputs.join_k_rad_m = 2.0 * mref::kPi;
    inputs.cut_k_rad_m = cut;
    inputs.intermediate_moments_device = tables.moments;
    inputs.resolved_moments_device = tables.moments + 6;
    inputs.elasticity_axis = sc::ElasticityAxis::explicit_nodes;
    inputs.elasticity_nodes_n_m = nodes.data();
    inputs.elasticity_node_count = 2;
    if (!log.status_ok("the test's tables", tables.tables.create(inputs, stream)) ||
        !wake_film::cuda_ok(log, "sync", cudaStreamSynchronize(stream)))
      return false;
    std::vector<wake_film::ProbeOut> out;
    if (!wake_film::run_probes(
            log,
            tables,
            {{static_cast<float>(theta), static_cast<float>(phi), {0.0f, 0.0f, 0.0f}}},
            stream,
            out))
      return false;
    q = out[0].clean_breaking_fraction;
    return log.at_least("premise: q > 0", q, 1e-6);
  }

  // ---- Breakers of one row ----

  // 1 where pool entry e of row t holds a breaker (nonzero amplitude in either polarization).
  inline std::vector<std::uint8_t> breakers(const Carriers& c,
                                            const sc::OceanLayout& layout,
                                            std::int64_t t = 0) {
    std::vector<std::uint8_t> present(static_cast<std::size_t>(layout.pool), 0);
    for (std::int64_t e = 0; e < layout.pool; ++e) {
      const std::int64_t carrier = 3 * layout.patches + e;
      present[static_cast<std::size_t>(e)] =
          std::norm(c.s(t, carrier, 0)) + std::norm(c.s(t, carrier, 1)) > 0.0 ? 1 : 0;
    }
    return present;
  }

  inline std::int64_t present_count(const std::vector<std::uint8_t>& present) {
    std::int64_t n = 0;
    for (const std::uint8_t p : present) n += p;
    return n;
  }

  // ---- The inverse normal CDF (bisection on erfc; |error| < 1e-14) ----

  inline double inverse_normal(double u) {
    double lo = -40.0, hi = 40.0;
    for (int i = 0; i < 200 && hi - lo > 1e-15; ++i) {
      const double mid = 0.5 * (lo + hi);
      (0.5 * std::erfc(-mid / std::sqrt(2.0)) < u ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
  }

}  // namespace sea_clutter_test::ambient_slope
