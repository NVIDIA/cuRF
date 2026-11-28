// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Helpers for the Kelvin checks, beside the helpers of the model checks (fakes.hpp,
// wake_support.hpp), which are reused unchanged:
// - CalmSea: a base IEnvironmentModel and ISeaCurrent with calm water, a uniform current and
//   a constant wind, so the wake's output minus the base is the Kelvin field alone;
// - PathKinematics: a track from a speed-through-water law U(t), a heading law psi(t) and the
//   current (straight, turning, serpentine, decelerating, crabbing);
// - SeaBoundKinematics: seakeeping-like kinematics (IBaseKinematics, IEnvironmentSource) for
//   the wake's one-sea check on its own vessels;
// - meshes: closed triangulated parabolic and truncated Wigley hulls, and OBJ hulls;
// - the Kelvin parameters as YAML, a small JSON reader for the diagnostics records, and sample()
//   of scene points at given times copied to host.
// Expected values never come from the wake plug-in.

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "calm_sea.hpp"
#include "kelvin_reference.hpp"
#include "kelvin_support_host.hpp"
#include "wake_support.hpp"

namespace wake_kelvin {

  using namespace wake_test;
  namespace support = ocean_surface_test;
  using support::CheckLog;

  // ---- The calm base sea ----

  class CalmSea final : public curf::IEnvironmentModel, public curf::ISeaCurrent {
   public:
    explicit CalmSea(std::array<double, 2> current_mps = {0.0, 0.0},
                     std::array<float, 2> wind_mps = {5.0F, 0.0F})
        : current_(current_mps), wind_(wind_mps) {}

    curf::ModelInfo info() const noexcept override {
      return {"wake_kelvin.calm_sea",
              "IEnvironmentModel",
              1,
              0,
              kBaseSeaBits,
              curf::ReusePolicy::immutable_model};
    }
    curf::Status prepare(const curf::RunContext&) noexcept override { return curf::success(); }
    std::uint32_t fields() const noexcept override { return kBaseSeaBits; }
    curf::Status reserve_samples(const curf::EnvSampleCapacity&,
                                 const curf::ExecCtx&) noexcept override {
      return curf::success();
    }
    void surface_current_mps(double* out_mps) const noexcept override {
      out_mps[0] = current_[0];
      out_mps[1] = current_[1];
    }

    curf::Status sample(std::uint32_t mask,
                        curf::Epoch,
                        const curf::TensorView& points,
                        const curf::TensorView& anchor,
                        const curf::TensorView& times,
                        const curf::TensorView& time_index,
                        const curf::EnvSampleOptions&,
                        curf::TensorView out,
                        const curf::ExecCtx& context) const noexcept override {
      if (mask == 0 || (mask & ~kBaseSeaBits) != 0)
        return curf::failure(curf::StatusCode::invalid_argument, "calm sea: fields");
      const CalmRow row = row_of(mask);
      const std::int64_t rows = points.rank == 2 ? points.shape[0] : 0;
      if (rows == 0) return curf::success();
      if (out.rank != 2 || out.shape[0] != rows || out.shape[1] != row.columns)
        return curf::failure(curf::StatusCode::invalid_argument, "calm sea: out shape");
      return to_status(calm_sea_fill(static_cast<float*>(out.data),
                                     rows,
                                     row,
                                     static_cast<const float*>(points.data),
                                     static_cast<const double*>(anchor.data),
                                     static_cast<const double*>(times.data),
                                     static_cast<const std::uint32_t*>(time_index.data),
                                     times.rank == 1 ? times.shape[0] : 0,
                                     context.stream));
    }

    curf::Status grid(curf::EnvField field,
                      const curf::GridSpec& spec,
                      curf::Epoch,
                      double,
                      curf::TensorView out,
                      const curf::ExecCtx& context) const noexcept override {
      if ((field & kBaseSeaBits) == 0 || (field & (field - 1)) != 0)
        return curf::failure(curf::StatusCode::invalid_argument, "calm sea: grid field");
      const CalmRow row = row_of(field);
      return to_status(calm_sea_fill(static_cast<float*>(out.data),
                                     static_cast<std::int64_t>(spec.nx) * spec.ny,
                                     row,
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     0,
                                     context.stream));
    }

    curf::Status spectral_moments(const curf::SpectralBand&,
                                  curf::TensorView out,
                                  const curf::ExecCtx& context) const noexcept override {
      return to_status(cudaMemsetAsync(out.data, 0, 6 * sizeof(double), context.stream));
    }

    // The column values of a mask, ascending bit order.
    CalmRow row_of(std::uint32_t mask) const {
      CalmRow row{};
      int c = 0;
      for (const std::uint32_t bit : mask_bits(mask)) {
        switch (bit) {
          case curf::kEnvElevation:
            row.values[c++] = 0.0F;
            break;
          case curf::kEnvSlope:
          case curf::kEnvDisplacement:
            row.values[c++] = 0.0F;
            row.values[c++] = 0.0F;
            break;
          case curf::kEnvOrbitalVelocity:
            row.values[c++] = static_cast<float>(current_[0]);
            row.values[c++] = static_cast<float>(current_[1]);
            row.values[c++] = 0.0F;
            break;
          case curf::kEnvWindVelocity:
            row.values[c++] = wind_[0];
            row.values[c++] = wind_[1];
            break;
          case curf::kEnvJacobian:
            row.values[c++] = 1.0F;
            break;
          default:  // velocity divergence
            row.values[c++] = 0.0F;
            break;
        }
      }
      row.columns = c;
      return row;
    }

   private:
    static curf::Status to_status(cudaError_t error) {
      return error == cudaSuccess
                 ? curf::success()
                 : curf::failure(curf::StatusCode::cuda_error, "calm sea: device fill");
    }

    std::array<double, 2> current_;
    std::array<float, 2> wind_;
  };

  // ---- Tracks ----

  // A track from a speed through water U(t) >= 0 along the heading psi(t), plus the uniform
  // current: ground velocity U (cos psi, sin psi) + current. Position p_anchor at t_anchor.
  // Straight constant-speed tracks are exact; others are integrated (Simpson on a 0.02 s
  // table, cubic Hermite between nodes: position error below 1e-9 m for the tests' laws).
  struct PathSpec {
    std::function<double(double)> speed = [](double) { return 0.0; };
    std::function<double(double)> heading = [](double) { return 0.0; };
    std::function<double(double)> heading_rate = [](double) { return 0.0; };
    std::array<double, 2> current{0.0, 0.0};
    double t_anchor = 0.0;
    std::array<double, 2> p_anchor{0.0, 0.0};
    double t_begin = -4000.0;
    double t_end = 4000.0;
    bool straight = false;  // constant speed and heading: exact positions
  };

  inline PathSpec straight_path(double U,
                                double heading_rad,
                                std::array<double, 2> position_at_zero,
                                std::array<double, 2> current = {0.0, 0.0}) {
    PathSpec spec;
    spec.speed = [U](double) { return U; };
    spec.heading = [heading_rad](double) { return heading_rad; };
    spec.current = current;
    spec.p_anchor = position_at_zero;
    spec.straight = true;
    return spec;
  }

  class PathKinematics final : public curf::IKinematics {
   public:
    PathKinematics(std::uint64_t entity, PathSpec spec) : entity_(entity), spec_(std::move(spec)) {
      if (spec_.straight) return;
      const double dt = 0.02;
      const auto steps = static_cast<std::int64_t>(std::ceil((spec_.t_end - spec_.t_begin) / dt));
      t0_ = spec_.t_begin;
      dt_ = (spec_.t_end - spec_.t_begin) / static_cast<double>(steps);
      const std::size_t n = static_cast<std::size_t>(steps) + 1;
      position_.assign(n, {0.0, 0.0});
      velocity_.resize(n);
      for (std::size_t i = 0; i < n; ++i) velocity_[i] = ground_velocity(t0_ + dt_ * i);
      // Integrate from the node nearest t_anchor, then shift so that p(t_anchor) = p_anchor.
      for (std::size_t i = 1; i < n; ++i) {
        const double ta = t0_ + dt_ * (i - 1);
        const auto mid = ground_velocity(ta + 0.5 * dt_);
        for (int a = 0; a < 2; ++a)
          position_[i][a] = position_[i - 1][a] +
                            dt_ / 6.0 * (velocity_[i - 1][a] + 4.0 * mid[a] + velocity_[i][a]);
      }
      const auto at_anchor = interpolate(spec_.t_anchor);
      for (auto& p : position_)
        for (int a = 0; a < 2; ++a) p[a] += spec_.p_anchor[a] - at_anchor[a];
    }

    curf::ModelInfo info() const noexcept override {
      return {"wake_kelvin.path", "IKinematics", 1, 0, 0, curf::ReusePolicy::immutable_model};
    }
    curf::Status prepare(const curf::RunContext&) noexcept override { return curf::success(); }
    std::uint64_t entity_id() const noexcept override { return entity_; }

    // Scene position (x, y) at t seconds since kCollectionEpochNs.
    std::array<double, 2> position(double t) const {
      if (spec_.straight) {
        const auto v = ground_velocity(t);
        return {spec_.p_anchor[0] + v[0] * (t - spec_.t_anchor),
                spec_.p_anchor[1] + v[1] * (t - spec_.t_anchor)};
      }
      return interpolate(t);
    }
    std::array<double, 2> ground_velocity(double t) const {
      const double U = spec_.speed(t), psi = spec_.heading(t);
      return {U * std::cos(psi) + spec_.current[0], U * std::sin(psi) + spec_.current[1]};
    }
    double heading(double t) const { return spec_.heading(t); }
    double speed(double t) const { return spec_.speed(t); }

    curf::Status pose(curf::Epoch epoch,
                      const curf::TensorView& t_s,
                      curf::TensorView pos,
                      curf::TensorView vel,
                      curf::TensorView attitude,
                      curf::TensorView angular_velocity) const noexcept override {
      try {
        std::vector<double> times;
        curf::Status status = read_f64(t_s, times);
        if (!curf::is_ok(status)) return status;
        const std::size_t n = times.size();
        std::vector<double> p(3 * n, 0.0), v(3 * n, 0.0), q(4 * n, 0.0), w(3 * n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
          const double t = seconds_since_collection(epoch, times[i]);
          if (!(t >= spec_.t_begin && t <= spec_.t_end))
            return curf::failure(curf::StatusCode::invalid_argument,
                                 "path kinematics: time outside the covered span");
          const auto xy = position(t);
          const auto g = ground_velocity(t);
          const double psi = spec_.heading(t);
          p[3 * i] = xy[0];
          p[3 * i + 1] = xy[1];
          v[3 * i] = g[0];
          v[3 * i + 1] = g[1];
          q[4 * i] = std::cos(0.5 * psi);
          q[4 * i + 3] = std::sin(0.5 * psi);
          w[3 * i + 2] = spec_.heading_rate(t);
        }
        status = put(pos, p);
        if (curf::is_ok(status)) status = put(vel, v);
        if (curf::is_ok(status)) status = put(attitude, q);
        if (curf::is_ok(status)) status = put(angular_velocity, w);
        return status;
      } catch (...) {
        return curf::failure(curf::StatusCode::internal, "path kinematics: exception");
      }
    }

   private:
    std::array<double, 2> interpolate(double t) const {
      const double s = std::clamp((t - t0_) / dt_, 0.0, static_cast<double>(position_.size() - 1));
      const std::size_t i = std::min(position_.size() - 2, static_cast<std::size_t>(s));
      const double u = s - static_cast<double>(i);
      const double h00 = (1 + 2 * u) * (1 - u) * (1 - u), h10 = u * (1 - u) * (1 - u);
      const double h01 = u * u * (3 - 2 * u), h11 = u * u * (u - 1);
      std::array<double, 2> out{};
      for (int a = 0; a < 2; ++a)
        out[a] = h00 * position_[i][a] + h10 * dt_ * velocity_[i][a] + h01 * position_[i + 1][a] +
                 h11 * dt_ * velocity_[i + 1][a];
      return out;
    }

    std::uint64_t entity_;
    PathSpec spec_;
    double t0_ = 0.0, dt_ = 1.0;
    std::vector<std::array<double, 2>> position_;
    std::vector<std::array<double, 2>> velocity_;
  };

  // Seakeeping-like kinematics: the base track's pose, a base (IBaseKinematics) and the sea it
  // moves on (IEnvironmentSource), for the wake's one-sea check on its own vessels.
  class SeaBoundKinematics final : public curf::IKinematics,
                                   public curf::IBaseKinematics,
                                   public curf::IEnvironmentSource {
   public:
    SeaBoundKinematics(const curf::IKinematics* base, const curf::IEnvironmentModel* sea)
        : base_(base), sea_(sea) {}
    curf::ModelInfo info() const noexcept override {
      return {"wake_kelvin.sea_bound", "IKinematics", 1, 0, 0, curf::ReusePolicy::immutable_model};
    }
    curf::Status prepare(const curf::RunContext&) noexcept override { return curf::success(); }
    std::uint64_t entity_id() const noexcept override { return base_->entity_id(); }
    curf::Status pose(curf::Epoch epoch,
                      const curf::TensorView& t_s,
                      curf::TensorView pos,
                      curf::TensorView vel,
                      curf::TensorView attitude,
                      curf::TensorView angular_velocity) const noexcept override {
      return base_->pose(epoch, t_s, pos, vel, attitude, angular_velocity);
    }
    const curf::IKinematics* base_kinematics() const noexcept override { return base_; }
    const curf::IEnvironmentModel* environment() const noexcept override { return sea_; }

   private:
    const curf::IKinematics* base_;
    const curf::IEnvironmentModel* sea_;
  };

  // An IRigidMesh over MeshData, carried by a bound kinematics (identity body transform).
  class TestMesh final : public curf::IModel, public curf::IRigidMesh {
   public:
    TestMesh(std::int64_t label, const curf::IKinematics* kinematics, MeshData data)
        : label_(label),
          kinematics_(kinematics),
          data_(std::move(data)),
          open_(data_.open_edges()) {}

    curf::ModelInfo info() const noexcept override {
      return {"wake_kelvin.mesh", "IComplexSceneMesh", 1, 0, 0, curf::ReusePolicy::immutable_model};
    }
    curf::Status prepare(const curf::RunContext&) noexcept override { return curf::success(); }
    std::int64_t mesh_vertex_count() const noexcept override {
      return static_cast<std::int64_t>(data_.vertices.size() / 3);
    }
    const double* mesh_vertices_m() const noexcept override { return data_.vertices.data(); }
    std::int64_t mesh_triangle_count() const noexcept override {
      return static_cast<std::int64_t>(data_.triangles.size() / 3);
    }
    const std::uint32_t* mesh_triangles() const noexcept override { return data_.triangles.data(); }
    std::int64_t mesh_open_edge_count() const noexcept override { return open_; }
    std::int64_t mesh_label() const noexcept override { return label_; }
    const curf::IKinematics* mesh_kinematics() const noexcept override { return kinematics_; }

    curf::Status mesh_poses(curf::Epoch epoch,
                            const double* times_s,
                            std::int64_t count,
                            curf::RigidPose* out) const noexcept override {
      if (kinematics_ == nullptr)
        return curf::failure(curf::StatusCode::invalid_argument, "test mesh: no kinematics");
      if (count <= 0) return curf::success();
      try {
        const std::size_t n = static_cast<std::size_t>(count);
        std::vector<double> t(times_s, times_s + n), p(3 * n), v(3 * n), q(4 * n);
        const auto view = [](double* data, std::int64_t rows, std::int64_t columns) {
          return support::tensor_view(data, curf::DType::f64, curf::Device::host, {rows, columns});
        };
        curf::TensorView times =
            support::tensor_view(t.data(), curf::DType::f64, curf::Device::host, {count});
        const curf::Status status = kinematics_->pose(epoch,
                                                      times,
                                                      view(p.data(), count, 3),
                                                      view(v.data(), count, 3),
                                                      view(q.data(), count, 4),
                                                      curf::TensorView{});
        if (!curf::is_ok(status)) return status;
        for (std::size_t i = 0; i < n; ++i) {
          const double w = q[4 * i], a = q[4 * i + 1], b = q[4 * i + 2], c = q[4 * i + 3];
          const double r[3][3] = {
              {1 - 2 * (b * b + c * c), 2 * (a * b - c * w), 2 * (a * c + b * w)},
              {2 * (a * b + c * w), 1 - 2 * (a * a + c * c), 2 * (b * c - a * w)},
              {2 * (a * c - b * w), 2 * (b * c + a * w), 1 - 2 * (a * a + b * b)}};
          for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column)
              out[i].rotation[row][column] = r[row][column];
            out[i].origin_m[row] = p[3 * i + row];
          }
        }
        return curf::success();
      } catch (...) {
        return curf::failure(curf::StatusCode::internal, "test mesh: exception");
      }
    }

   private:
    std::int64_t label_;
    const curf::IKinematics* kinematics_;
    MeshData data_;
    std::int64_t open_;
  };

  // ---- Kelvin parameters ----

  // The validity warning for a full hull at low speed, mesh C_B >= 0.75 and Fn < 0.2, exactly
  // as the record lists it.
  inline constexpr const char* kFullHullWarning =
      "full hull at low Fn (C_B >= 0.75): calibrated Kelvin amplitude may be about 9x measured, as "
      "on JBC";

  struct KelvinParams {
    bool kelvin = true;
    std::string evaluation = "per_pulse";
    std::optional<std::int64_t> frozen_epoch_gps_ns;
    std::optional<double> max_age_s;
    std::optional<double> kelvin_k_max_rad_m;
    std::optional<double> kelvin_history_s;
    std::array<int, 3> refinement{0, 0, 0};  // x, z, t
    bool diagnostics = true;
    // The per-vessel kelvin_amplitude_scale written for every vessel passed to kelvin_yaml. The
    // Kelvin checks test thin-ship theory, so it is 1; absent leaves the production calibration.
    std::optional<double> kelvin_amplitude_scale = 1.0;
  };

  // The Kelvin parameters as YAML; with kelvin_amplitude_scale set, one vessels entry per distinct
  // mesh id among `vessels` (each must be an IRigidMesh) carries it.
  inline std::string kelvin_yaml(const KelvinParams& p,
                                 const std::vector<curf::IModel*>& vessels = {}) {
    std::string yaml = "components: {kelvin: " + flag(p.kelvin) +
                       ", film: false, bubbles: false, foam: false}\n"
                       "evaluation: " +
                       p.evaluation + "\n";
    if (p.frozen_epoch_gps_ns)
      yaml += "frozen_epoch_gps_ns: " + std::to_string(*p.frozen_epoch_gps_ns) + "\n";
    if (p.max_age_s) yaml += "max_age_s: " + support::yaml_real(*p.max_age_s) + "\n";
    if (p.kelvin_k_max_rad_m)
      yaml += "kelvin_k_max_rad_m: " + support::yaml_real(*p.kelvin_k_max_rad_m) + "\n";
    if (p.kelvin_history_s)
      yaml += "kelvin_history_s: " + support::yaml_real(*p.kelvin_history_s) + "\n";
    if (p.refinement != std::array<int, 3>{0, 0, 0})
      yaml += "kelvin_refinement: {x: " + std::to_string(p.refinement[0]) +
              ", z: " + std::to_string(p.refinement[1]) +
              ", t: " + std::to_string(p.refinement[2]) + "}\n";
    if (p.kelvin_amplitude_scale) {
      std::vector<std::int64_t> labels;
      for (curf::IModel* vessel : vessels)
        if (const auto* mesh = dynamic_cast<const curf::IRigidMesh*>(vessel))
          if (std::find(labels.begin(), labels.end(), mesh->mesh_label()) == labels.end())
            labels.push_back(mesh->mesh_label());
      for (std::size_t i = 0; i < labels.size(); ++i)
        yaml += std::string(i == 0 ? "vessels: [" : ", ") +
                "{mesh_id: " + std::to_string(labels[i]) +
                ", kelvin_amplitude_scale: " + support::yaml_real(*p.kelvin_amplitude_scale) + "}" +
                (i + 1 == labels.size() ? "]\n" : "");
    }
    yaml += "diagnostics: " + flag(p.diagnostics) + "\n";
    return yaml;
  }

  // ---- A small JSON reader for the diagnostics records ----

  struct Json {
    enum class Kind { null_value, boolean, number, string, array, object } kind = Kind::null_value;
    bool boolean = false;
    double number = std::numeric_limits<double>::quiet_NaN();
    std::string text;
    std::vector<Json> items;
    std::vector<std::pair<std::string, Json>> members;

    const Json* get(const std::string& key) const {
      for (const auto& [name, value] : members)
        if (name == key) return &value;
      return nullptr;
    }
    double num(const std::string& key) const {
      const Json* v = get(key);
      return v != nullptr && v->kind == Kind::number ? v->number
                                                     : std::numeric_limits<double>::quiet_NaN();
    }
    std::string str(const std::string& key) const {
      const Json* v = get(key);
      return v != nullptr && v->kind == Kind::string ? v->text : std::string();
    }
    bool is_null(const std::string& key) const {
      const Json* v = get(key);
      return v != nullptr && v->kind == Kind::null_value;
    }
  };

  class JsonReader {
   public:
    explicit JsonReader(const std::string& text) : s_(text) {}
    bool parse(Json& out) {
      pos_ = 0;
      return value(out);
    }

   private:
    void space() {
      while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    bool literal(const char* word) {
      const std::size_t n = std::strlen(word);
      if (s_.compare(pos_, n, word) != 0) return false;
      pos_ += n;
      return true;
    }
    bool string(std::string& out) {
      if (pos_ >= s_.size() || s_[pos_] != '"') return false;
      ++pos_;
      out.clear();
      while (pos_ < s_.size() && s_[pos_] != '"') {
        if (s_[pos_] == '\\' && pos_ + 1 < s_.size()) ++pos_;
        out.push_back(s_[pos_++]);
      }
      if (pos_ >= s_.size()) return false;
      ++pos_;
      return true;
    }
    bool value(Json& out) {
      space();
      if (pos_ >= s_.size()) return false;
      const char c = s_[pos_];
      if (c == '{') {
        out.kind = Json::Kind::object;
        ++pos_;
        space();
        if (pos_ < s_.size() && s_[pos_] == '}') return ++pos_, true;
        while (true) {
          space();
          std::string key;
          if (!string(key)) return false;
          space();
          if (pos_ >= s_.size() || s_[pos_] != ':') return false;
          ++pos_;
          Json member;
          if (!value(member)) return false;
          out.members.emplace_back(std::move(key), std::move(member));
          space();
          if (pos_ < s_.size() && s_[pos_] == ',') {
            ++pos_;
            continue;
          }
          if (pos_ < s_.size() && s_[pos_] == '}') return ++pos_, true;
          return false;
        }
      }
      if (c == '[') {
        out.kind = Json::Kind::array;
        ++pos_;
        space();
        if (pos_ < s_.size() && s_[pos_] == ']') return ++pos_, true;
        while (true) {
          Json item;
          if (!value(item)) return false;
          out.items.push_back(std::move(item));
          space();
          if (pos_ < s_.size() && s_[pos_] == ',') {
            ++pos_;
            continue;
          }
          if (pos_ < s_.size() && s_[pos_] == ']') return ++pos_, true;
          return false;
        }
      }
      if (c == '"') {
        out.kind = Json::Kind::string;
        return string(out.text);
      }
      if (literal("true")) return out.kind = Json::Kind::boolean, out.boolean = true, true;
      if (literal("false")) return out.kind = Json::Kind::boolean, out.boolean = false, true;
      if (literal("null")) return out.kind = Json::Kind::null_value, true;
      const char* begin = s_.c_str() + pos_;
      char* end = nullptr;
      out.number = std::strtod(begin, &end);
      if (end == begin) return false;
      out.kind = Json::Kind::number;
      pos_ += static_cast<std::size_t>(end - begin);
      return true;
    }

    const std::string& s_;
    std::size_t pos_ = 0;
  };

  // Every diagnostics record in captured stderr text whose "event" is `event`.
  inline std::vector<Json> diagnostics_records(const std::string& text, const std::string& event) {
    std::vector<Json> out;
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
      const std::size_t at = line.find(kDiagnosticsLine);
      if (at == std::string::npos) continue;
      Json record;
      // The reader keeps a reference to its text: bind the record to a local first.
      const std::string text = line.substr(at + std::strlen(kDiagnosticsLine));
      JsonReader reader(text);
      if (reader.parse(record) && record.str("event") == event) out.push_back(std::move(record));
    }
    return out;
  }

  // The kelvin_vessel record of one mesh id (the last one), or null.
  inline const Json* vessel_record(const std::vector<Json>& records, std::int64_t mesh_id) {
    const Json* found = nullptr;
    for (const Json& record : records)
      if (record.num("mesh_id") == static_cast<double>(mesh_id)) found = &record;
    return found;
  }

  // ---- The scenario: plug-ins, runtime, base sea, timeline, wake ----

  // The timeline's run span: FakeTimeline has no look-back and a
  // receive span of axis0 + 16 * axis_step = 1e-5 + 1.6e-7 s.
  inline constexpr double kReceiveSpan_s = 1e-5 + 16 * 1e-8;
  inline double run_first(const std::vector<double>& pulses) {
    return *std::min_element(pulses.begin(), pulses.end());
  }
  inline double run_last(const std::vector<double>& pulses) {
    return *std::max_element(pulses.begin(), pulses.end()) + kReceiveSpan_s;
  }
  inline double run_center(const std::vector<double>& pulses) {
    return 0.5 * (run_first(pulses) + run_last(pulses));
  }

  struct Scenario {
    Plugins plugins;
    support::ModelRuntime runtime;
    CompleteContext context;

    bool start(CheckLog& log, const std::string& ocean_plugin, const std::string& wake_plugin) {
      return plugins.load(log, ocean_plugin) && plugins.load(log, wake_plugin) &&
             runtime.create(log);
    }
  };

  struct Region {
    double min_x, min_y, max_x, max_y;
  };

  // A wake created, bound, prepared, leased and reserved; stderr of those steps kept.
  struct WakeRun {
    Wake wake;
    std::string log_text;
    curf::Status status{curf::StatusCode::ok, "ok"};

    bool ready(CheckLog& log,
               Scenario& scenario,
               const KelvinParams& params,
               curf::IModel* sea,
               const std::vector<curf::IModel*>& vessels,
               curf::IModel* timeline,
               const Region& region,
               std::int64_t max_points,
               std::int32_t max_times,
               bool echo = true) {
      support::StderrCapture capture;
      capture.begin();
      bool ok = wake.create_yaml(log, scenario.plugins, kelvin_yaml(params, vessels));
      if (ok) status = wake.bind(scenario.plugins, sea, vessels, timeline);
      if (ok && curf::is_ok(status))
        status = wake.environment->prepare(scenario.context.run(scenario.runtime));
      if (ok && curf::is_ok(status) && !scenario.runtime.lease_workspace(log, *wake.environment))
        ok = false;
      if (ok && curf::is_ok(status)) {
        const auto capacity = capacity_box(max_points,
                                           max_times,
                                           wake.environment->fields(),
                                           region.min_x,
                                           region.min_y,
                                           region.max_x,
                                           region.max_y);
        status = wake.environment->reserve_samples(capacity, scenario.runtime.context());
        if (curf::is_ok(status) && cudaStreamSynchronize(scenario.runtime.stream()) != cudaSuccess)
          status = curf::failure(curf::StatusCode::cuda_error, "synchronize after reserve");
      }
      log_text = capture.end();
      if (echo && !log_text.empty()) std::cout << log_text;
      return ok && log.status_ok("create, bind, prepare and reserve the wake", status);
    }
  };

  // Scene points at times (s since kCollectionEpochNs), sampled in one call: anchor at the
  // first point; time table = the distinct times; returns f32 [N, columns(mask)] on host.
  struct SamplePlan {
    std::vector<std::array<double, 2>> points;
    std::vector<double> table_s;
    std::vector<std::uint32_t> index;
    // The sample() anchor; when absent, the first point rounded to whole meters. Calls whose
    // values are compared bitwise share one anchor, so their FP64 positions are identical.
    std::optional<std::array<double, 2>> anchor;
  };

  inline SamplePlan at_time(const std::vector<std::array<double, 2>>& points, double t) {
    return {points, {t}, std::vector<std::uint32_t>(points.size(), 0u), std::nullopt};
  }

  inline curf::Status sample_plan(CheckLog& log,
                                  const curf::IEnvironmentModel& model,
                                  support::ModelRuntime& runtime,
                                  std::uint32_t mask,
                                  const SamplePlan& plan,
                                  double k_max,
                                  std::vector<float>& host) {
    Query query;
    const double ax = plan.anchor           ? (*plan.anchor)[0]
                      : plan.points.empty() ? 0.0
                                            : std::round(plan.points[0][0]);
    const double ay = plan.anchor           ? (*plan.anchor)[1]
                      : plan.points.empty() ? 0.0
                                            : std::round(plan.points[0][1]);
    query.points.anchor = {ax, ay, 0.0};
    for (const auto& p : plan.points)
      query.points.points.push_back(
          {static_cast<float>(p[0] - ax), static_cast<float>(p[1] - ay), 0.0F});
    for (const double t : plan.table_s) query.table.times_s.push_back(t);
    query.table.index = plan.index;
    query.invalid.assign(plan.points.size(), false);
    curf::EnvSampleOptions options;
    options.k_max_rad_m = k_max;
    return sample_into(log,
                       model,
                       runtime,
                       mask,
                       query,
                       curf::Epoch{kCollectionEpochNs},
                       options,
                       host);
  }

  // Column c of an f32 [N, K] host table as doubles.
  inline std::vector<double> column(const std::vector<float>& table, int columns, int c) {
    std::vector<double> out(table.size() / static_cast<std::size_t>(columns));
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = table[i * columns + c];
    return out;
  }

  // The first column of field `bit` inside mask (ascending bit order, field_components widths).
  inline int column_of(std::uint32_t mask, std::uint32_t bit) {
    int c = 0;
    for (const std::uint32_t b : mask_bits(mask)) {
      if (b == bit) return c;
      c += field_components(b);
    }
    return -1;
  }

  // Ship-frame points: (X, y) relative to the body origin at `origin`, heading psi -> scene.
  inline std::array<double, 2> to_scene(std::array<double, 2> origin,
                                        double psi,
                                        double X,
                                        double y) {
    return {origin[0] + X * std::cos(psi) - y * std::sin(psi),
            origin[1] + X * std::sin(psi) + y * std::cos(psi)};
  }

  inline Region bounding_region(const std::vector<std::array<double, 2>>& points, double margin) {
    Region r{1e300, 1e300, -1e300, -1e300};
    for (const auto& p : points) {
      r.min_x = std::min(r.min_x, p[0]);
      r.min_y = std::min(r.min_y, p[1]);
      r.max_x = std::max(r.max_x, p[0]);
      r.max_y = std::max(r.max_y, p[1]);
    }
    return {r.min_x - margin, r.min_y - margin, r.max_x + margin, r.max_y + margin};
  }

  // ---- The Kelvin cuts (spacing h) ----

  struct Cut {
    std::string name;
    std::vector<double> X, y;
    bool longitudinal;
  };

  // Longitudinal y = 0.5 L, 1 L for X in [-3 L, 0]; transverse X = -L, -2 L for y in [0, 2 L];
  // scaled by `scale` (the container ship at pi/0.5 uses a reduced region).
  inline std::vector<Cut> kelvin_cuts(double L, double h, double scale = 1.0) {
    std::vector<Cut> cuts;
    for (double yc : {0.5, 1.0}) {
      Cut cut{"y=" + support::format(yc, 2) + "L", {}, {}, true};
      for (double X = -3.0 * L * scale; X <= 1e-9; X += h) {
        cut.X.push_back(X);
        cut.y.push_back(yc * L * scale);
      }
      cuts.push_back(cut);
    }
    for (double xc : {-1.0, -2.0}) {
      Cut cut{"X=" + support::format(xc, 2) + "L", {}, {}, false};
      for (double y = 0.0; y <= 2.0 * L * scale + 1e-9; y += h) {
        cut.X.push_back(xc * L * scale);
        cut.y.push_back(y);
      }
      cuts.push_back(cut);
    }
    return cuts;
  }

}  // namespace wake_kelvin
