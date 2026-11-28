// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Test models for the wake contract and model checks,
// bound directly through ModelBindings without a composer:
// - FakeKinematics: an IKinematics on a straight line at constant velocity that covers only a
//   stated time span and refuses (invalid_argument) any pose outside it, like a seakeeping
//   table; it counts its pose calls and the times they asked for;
// - FakeSeakeeping: a FakeKinematics that also implements IBaseKinematics and returns a bound
//   base track (or null);
// - FakeMesh: an IRigidMesh, a closed box hull (12 triangles) at its rest waterline z = 0,
//   carried by a bound IKinematics;
// - FakeTimeline: a bounded (or open-ended) ITimeline with given receive times, no look-back;
// - FakeSea: an IEnvironmentModel that is not a layer and supports nothing (contract checks);
// - FakeLayer: an IEnvironmentModel and IEnvironmentLayer over a base (null allowed) that
//   forwards every call to it, and lists the base's waves (IWaveComponents) when the base does.
// Times of the fakes are seconds since kCollectionEpochNs. They need only the contracts and
// cudart (device tensors are filled with synchronous copies; the fakes are setup-time models).

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/runtime/stage_io.hpp>
#include <curf/simulator/stage.hpp>
#include <initializer_list>
#include <limits>
#include <utility>
#include <vector>

namespace wake_test {

  // The collection epoch of every fake timeline, and the reference of the fakes' times.
  inline constexpr std::int64_t kCollectionEpochNs = 1300000000000000000;
  inline constexpr double kInfinity = std::numeric_limits<double>::infinity();

  // The three wake bits and the static capabilities of curf.wake.vessels, which include
  // kEnvAmbientSlope.
  inline constexpr std::uint32_t kWakeBits =
      curf::kEnvFilmElasticity | curf::kEnvBubbleFraction | curf::kEnvFoamCoverage;
  inline constexpr std::uint32_t kBaseSeaBits =
      curf::kEnvElevation | curf::kEnvSlope | curf::kEnvOrbitalVelocity | curf::kEnvWindVelocity |
      curf::kEnvDisplacement | curf::kEnvJacobian | curf::kEnvVelocityDivergence;
  inline constexpr std::uint32_t kWakeCapabilities =
      kBaseSeaBits | kWakeBits | curf::kEnvAmbientSlope;

  // ---- Tensor helpers (host or CUDA views) ----

  inline std::size_t dtype_bytes(curf::DType dtype) {
    switch (dtype) {
      case curf::DType::f64:
      case curf::DType::i64:
      case curf::DType::u64:
        return 8;
      case curf::DType::f32:
      case curf::DType::i32:
      case curf::DType::u32:
        return 4;
      case curf::DType::u16:
      case curf::DType::i16:
        return 2;
      case curf::DType::u8:
      case curf::DType::i8:
        return 1;
      default:
        return 0;
    }
  }

  inline std::int64_t element_count(const curf::TensorView& view) {
    std::int64_t count = 1;
    for (int axis = 0; axis < view.rank; ++axis) count *= view.shape[axis];
    return view.rank == 0 ? 0 : count;
  }

  // Copies host bytes into a view (host memcpy, or a device copy between two device-wide
  // synchronizations: the fakes do not know the caller's stream, which may be non-blocking and
  // so not ordered with the legacy stream; they are setup-time models, never captured).
  inline curf::Status put_bytes(const curf::TensorView& view, const void* bytes, std::size_t size) {
    if (view.data == nullptr || size == 0) return curf::success();
    if (view.device == curf::Device::cuda) {
      return cudaDeviceSynchronize() == cudaSuccess &&
                     cudaMemcpy(view.data, bytes, size, cudaMemcpyHostToDevice) == cudaSuccess &&
                     cudaDeviceSynchronize() == cudaSuccess
                 ? curf::success()
                 : curf::failure(curf::StatusCode::cuda_error, "fake: device copy failed");
    }
    std::memcpy(view.data, bytes, size);
    return curf::success();
  }

  // Writes values (converted to the view's dtype) into the first values.size() elements; an
  // empty view is skipped.
  template <typename Value>
  curf::Status put(const curf::TensorView& view, const std::vector<Value>& values) {
    if (view.data == nullptr) return curf::success();
    std::vector<unsigned char> bytes(values.size() * dtype_bytes(view.dtype));
    for (std::size_t i = 0; i < values.size(); ++i) {
      unsigned char* at = bytes.data() + i * dtype_bytes(view.dtype);
      switch (view.dtype) {
        case curf::DType::f64: {
          const double value = static_cast<double>(values[i]);
          std::memcpy(at, &value, 8);
          break;
        }
        case curf::DType::f32: {
          const float value = static_cast<float>(values[i]);
          std::memcpy(at, &value, 4);
          break;
        }
        case curf::DType::i64: {
          const auto value = static_cast<std::int64_t>(values[i]);
          std::memcpy(at, &value, 8);
          break;
        }
        case curf::DType::u32: {
          const auto value = static_cast<std::uint32_t>(values[i]);
          std::memcpy(at, &value, 4);
          break;
        }
        case curf::DType::i32: {
          const auto value = static_cast<std::int32_t>(values[i]);
          std::memcpy(at, &value, 4);
          break;
        }
        case curf::DType::u8: {
          const auto value = static_cast<std::uint8_t>(values[i]);
          std::memcpy(at, &value, 1);
          break;
        }
        default:
          return curf::failure(curf::StatusCode::not_supported, "fake: unsupported dtype");
      }
    }
    return put_bytes(view, bytes.data(), bytes.size());
  }

  // Zeros every element of a nonempty view.
  inline curf::Status put_zeros(const curf::TensorView& view) {
    if (view.data == nullptr) return curf::success();
    const std::vector<unsigned char> zeros(
        static_cast<std::size_t>(element_count(view)) * dtype_bytes(view.dtype),
        0);
    return put_bytes(view, zeros.data(), zeros.size());
  }

  // Reads an f64 [N] view (host or CUDA) into host memory.
  inline curf::Status read_f64(const curf::TensorView& view, std::vector<double>& out) {
    if (view.dtype != curf::DType::f64 || view.rank != 1 || view.shape[0] < 0)
      return curf::failure(curf::StatusCode::invalid_argument, "fake: t_s must be f64 [N]");
    out.assign(static_cast<std::size_t>(view.shape[0]), 0.0);
    if (out.empty()) return curf::success();
    if (view.data == nullptr)
      return curf::failure(curf::StatusCode::invalid_argument, "fake: null t_s");
    if (view.device == curf::Device::cuda) {
      // The caller's writes to t_s may still be queued on its own stream (see put_bytes).
      return cudaDeviceSynchronize() == cudaSuccess &&
                     cudaMemcpy(out.data(), view.data, out.size() * 8, cudaMemcpyDeviceToHost) ==
                         cudaSuccess
                 ? curf::success()
                 : curf::failure(curf::StatusCode::cuda_error, "fake: device copy failed");
    }
    std::memcpy(out.data(), view.data, out.size() * 8);
    return curf::success();
  }

  inline double seconds_since_collection(curf::Epoch epoch, double t_s) {
    return static_cast<double>(epoch.gps_ns - kCollectionEpochNs) * 1e-9 + t_s;
  }

  // ---- Kinematics ----

  // A straight track at constant velocity and heading along the velocity, covering
  // [first_s, last_s] seconds since kCollectionEpochNs (infinite ends allowed).
  struct Track {
    double first_s = -kInfinity;
    double last_s = kInfinity;
    std::array<double, 3> position_m{0.0, 200.0, 0.0};  // at kCollectionEpochNs
    std::array<double, 3> velocity_m_s{5.0, 0.0, 0.0};
  };

  class FakeKinematics : public curf::IKinematics {
   public:
    FakeKinematics(std::uint64_t entity, Track track) : entity_(entity), track_(track) {}

    curf::ModelInfo info() const noexcept override {
      return {"wake_test.kinematics", "IKinematics", 1, 0, 0, curf::ReusePolicy::immutable_model};
    }
    curf::Status prepare(const curf::RunContext&) noexcept override { return curf::success(); }
    std::uint64_t entity_id() const noexcept override { return entity_; }

    curf::Status pose(curf::Epoch epoch,
                      const curf::TensorView& t_s,
                      curf::TensorView pos,
                      curf::TensorView vel,
                      curf::TensorView attitude,
                      curf::TensorView angular_velocity) const noexcept override {
      calls_.fetch_add(1);
      try {
        std::vector<double> times;
        curf::Status status = read_f64(t_s, times);
        if (!curf::is_ok(status)) return status;
        const std::size_t n = times.size();
        std::vector<double> p(3 * n), v(3 * n), q(4 * n), w(3 * n, 0.0);
        const double heading = std::atan2(track_.velocity_m_s[1], track_.velocity_m_s[0]);
        for (std::size_t i = 0; i < n; ++i) {
          const double t = seconds_since_collection(epoch, times[i]);
          note_time(t);
          if (!(t >= track_.first_s && t <= track_.last_s))
            return curf::failure(curf::StatusCode::invalid_argument,
                                 "fake kinematics: time outside the covered span");
          for (int axis = 0; axis < 3; ++axis) {
            p[3 * i + axis] = track_.position_m[axis] + track_.velocity_m_s[axis] * t;
            v[3 * i + axis] = track_.velocity_m_s[axis];
          }
          q[4 * i + 0] = std::cos(0.5 * heading);
          q[4 * i + 3] = std::sin(0.5 * heading);
        }
        status = put(pos, p);
        if (curf::is_ok(status)) status = put(vel, v);
        if (curf::is_ok(status)) status = put(attitude, q);
        if (curf::is_ok(status)) status = put(angular_velocity, w);
        return status;
      } catch (...) {
        return curf::failure(curf::StatusCode::internal, "fake kinematics: exception");
      }
    }

    // Report-only observations: pose calls and the earliest and latest time they asked for.
    std::int64_t calls() const { return calls_.load(); }
    double earliest_s() const { return earliest_; }
    double latest_s() const { return latest_; }
    const Track& track() const { return track_; }

   private:
    void note_time(double t) const {
      earliest_ = std::min(earliest_, t);
      latest_ = std::max(latest_, t);
    }

    std::uint64_t entity_;
    Track track_;
    mutable std::atomic<std::int64_t> calls_{0};
    mutable double earliest_ = kInfinity;
    mutable double latest_ = -kInfinity;
  };

  // Outer kinematics that name a base track (IBaseKinematics), as seakeeping does.
  class FakeSeakeeping final : public FakeKinematics, public curf::IBaseKinematics {
   public:
    FakeSeakeeping(std::uint64_t entity, Track track, const curf::IKinematics* base)
        : FakeKinematics(entity, track), base_(base) {}
    const curf::IKinematics* base_kinematics() const noexcept override { return base_; }

   private:
    const curf::IKinematics* base_;
  };

  // ---- A closed box hull ----

  class FakeMesh final : public curf::IModel, public curf::IRigidMesh {
   public:
    // A box x in [-L/2, L/2], y in [-B/2, B/2], z in [-T, F]: closed, every edge used twice.
    FakeMesh(std::int64_t label,
             const curf::IKinematics* kinematics,
             double length_m = 40.0,
             double beam_m = 8.0,
             double draft_m = 3.0,
             double freeboard_m = 4.0)
        : label_(label), kinematics_(kinematics) {
      const double x[2] = {-0.5 * length_m, 0.5 * length_m};
      const double y[2] = {-0.5 * beam_m, 0.5 * beam_m};
      const double z[2] = {-draft_m, freeboard_m};
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
          for (int k = 0; k < 2; ++k) vertices_.insert(vertices_.end(), {x[i], y[j], z[k]});
      // Vertex index = 4 i + 2 j + k; two outward triangles per face.
      const std::uint32_t faces[12][3] = {{0, 1, 3},
                                          {0, 3, 2},  // x = -L/2
                                          {4, 6, 7},
                                          {4, 7, 5},  // x = +L/2
                                          {0, 4, 5},
                                          {0, 5, 1},  // y = -B/2
                                          {2, 3, 7},
                                          {2, 7, 6},  // y = +B/2
                                          {0, 2, 6},
                                          {0, 6, 4},  // z = -T
                                          {1, 5, 7},
                                          {1, 7, 3}};  // z = +F
      for (const auto& face : faces)
        triangles_.insert(triangles_.end(), {face[0], face[1], face[2]});
    }

    curf::ModelInfo info() const noexcept override {
      return {"wake_test.mesh", "IComplexSceneMesh", 1, 0, 0, curf::ReusePolicy::immutable_model};
    }
    curf::Status prepare(const curf::RunContext&) noexcept override { return curf::success(); }

    std::int64_t mesh_vertex_count() const noexcept override {
      return static_cast<std::int64_t>(vertices_.size() / 3);
    }
    const double* mesh_vertices_m() const noexcept override { return vertices_.data(); }
    std::int64_t mesh_triangle_count() const noexcept override {
      return static_cast<std::int64_t>(triangles_.size() / 3);
    }
    const std::uint32_t* mesh_triangles() const noexcept override { return triangles_.data(); }
    std::int64_t mesh_open_edge_count() const noexcept override { return 0; }
    std::int64_t mesh_label() const noexcept override { return label_; }
    const curf::IKinematics* mesh_kinematics() const noexcept override { return kinematics_; }

    // The kinematics pose with an identity body transform.
    curf::Status mesh_poses(curf::Epoch epoch,
                            const double* times_s,
                            std::int64_t count,
                            curf::RigidPose* out) const noexcept override {
      if (kinematics_ == nullptr)
        return curf::failure(curf::StatusCode::invalid_argument, "fake mesh: no kinematics");
      if (count <= 0) return curf::success();
      try {
        const std::size_t n = static_cast<std::size_t>(count);
        std::vector<double> t(times_s, times_s + n), p(3 * n), v(3 * n), q(4 * n);
        const curf::TensorView empty{};
        const curf::Status status = kinematics_->pose(epoch,
                                                      host_view(t.data(), {count}),
                                                      host_view(p.data(), {count, 3}),
                                                      host_view(v.data(), {count, 3}),
                                                      host_view(q.data(), {count, 4}),
                                                      empty);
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
        return curf::failure(curf::StatusCode::internal, "fake mesh: exception");
      }
    }

   private:
    static curf::TensorView host_view(double* data, std::initializer_list<std::int64_t> shape) {
      curf::TensorView view{};
      view.data = data;
      view.dtype = curf::DType::f64;
      view.device = curf::Device::host;
      view.rank = static_cast<std::uint8_t>(shape.size());
      view.device_id = -1;
      int axis = 0;
      for (const std::int64_t extent : shape) view.shape[axis++] = extent;
      return view;
    }

    std::int64_t label_;
    const curf::IKinematics* kinematics_;
    std::vector<double> vertices_;
    std::vector<std::uint32_t> triangles_;
  };

  // ---- A timeline ----

  // Windows at the given receive times (s since kCollectionEpochNs), each with its nominal
  // transmission at the same time; no look-back; fast time, 16 samples from 10 us at 10 ns.
  class FakeTimeline final : public curf::ITimeline {
   public:
    explicit FakeTimeline(std::vector<double> receive_s, bool open_ended = false)
        : receive_s_(std::move(receive_s)), open_ended_(open_ended) {}

    curf::ModelInfo info() const noexcept override {
      return {"wake_test.timeline", "ITimeline", 1, 0, 0, curf::ReusePolicy::immutable_model};
    }
    curf::Status prepare(const curf::RunContext&) noexcept override { return curf::success(); }

    curf::Status describe(curf::TimelineDescription& out) const noexcept override {
      out = curf::TimelineDescription{};
      out.domain = curf::Domain::fast_time;
      out.sample_count = 16;
      out.axis0 = 1e-5;
      out.axis_step = 1e-8;
      out.collection_id = 1;
      out.collection_epoch = curf::Epoch{kCollectionEpochNs};
      out.first_window = 0;
      out.planned_windows = open_ended_ ? -1 : windows_count();
      out.carrier_hz = 1e10;
      out.pri_s = 0.0;
      out.lookback_s = 0.0;
      out.tx_loss = 1.0;
      out.receiver_id = 7;
      out.transmitter_id = 7;
      out.tx_phase_ref_id = 1;
      out.rx_phase_ref_id = 1;
      out.nominal_rx_jones = {curf::c64{1.0F, 0.0F}, curf::c64{0.0F, 0.0F}};
      out.nominal_rx_jones_authored = false;
      out.bounded = !open_ended_;
      out.uniform_pri = false;
      out.constant_carrier = true;
      return curf::success();
    }

    std::int64_t total_windows() const noexcept override {
      return open_ended_ ? -1 : windows_count();
    }

    curf::Status transmit_history(std::int64_t first,
                                  std::int32_t count,
                                  curf::Epoch epoch,
                                  curf::TransmitSlice& out) const noexcept override {
      std::vector<std::size_t> rows;
      for (std::int64_t w = first; w < first + count; ++w)
        if (w >= 0 && w < windows_count()) rows.push_back(static_cast<std::size_t>(w));
      return fill_transmissions(rows, epoch, out);
    }

    curf::Status units(std::int64_t from_window,
                       std::int32_t max_units,
                       curf::TimelineUnit* out,
                       std::int32_t* unit_count) const noexcept override {
      *unit_count = 0;
      if (max_units < 1 || from_window >= windows_count()) return curf::success();
      out[0] = {from_window, static_cast<std::int32_t>(windows_count() - from_window)};
      *unit_count = 1;
      return curf::success();
    }

    curf::Status windows(std::int64_t first,
                         std::int32_t count,
                         curf::Epoch epoch,
                         curf::Windows& windows,
                         curf::WindowSar& sar) const noexcept override {
      if (first < 0 || count < 0 || first + count > windows_count())
        return curf::failure(curf::StatusCode::invalid_argument,
                             "fake timeline: windows out of range");
      try {
        const std::size_t n = static_cast<std::size_t>(count);
        std::vector<double> receive(n), axis0(n, 1e-5), step(n, 1e-8);
        std::vector<std::int64_t> nominal(n);
        std::vector<std::uint32_t> beam(n, 0), phase(n, 1);
        for (std::size_t i = 0; i < n; ++i) {
          const std::size_t w = static_cast<std::size_t>(first) + i;
          receive[i] = seconds_from(epoch) + receive_s_[w];
          nominal[i] = 1000 + static_cast<std::int64_t>(w);
        }
        curf::Status status = put(windows.NominalTx, nominal);
        if (curf::is_ok(status)) status = put(windows.RcvTime, receive);
        if (curf::is_ok(status)) status = put_zeros(windows.RcvPos);
        if (curf::is_ok(status)) status = put_zeros(windows.RcvVel);
        if (curf::is_ok(status)) status = put(windows.RcvAtt, unit_quaternions(n));
        if (curf::is_ok(status)) status = put(windows.SC0, axis0);
        if (curf::is_ok(status)) status = put(windows.SCSS, step);
        if (curf::is_ok(status)) status = put(windows.RxBeamId, beam);
        if (curf::is_ok(status)) status = put(windows.RxPhaseRefId, phase);
        if (curf::is_ok(status)) status = put(windows.AmpSF, std::vector<double>(n, 1.0));
        if (curf::is_ok(status)) status = put_zeros(windows.BlankBegin);
        if (curf::is_ok(status)) status = put_zeros(windows.BlankEnd);
        for (curf::TensorView* view : {&sar.SRPPos,
                                       &sar.aFDOP,
                                       &sar.aFRR1,
                                       &sar.aFRR2,
                                       &sar.TOA1,
                                       &sar.TOA2,
                                       &sar.TDTropoSRP,
                                       &sar.SIGNAL})
          if (curf::is_ok(status)) status = put_zeros(*view);
        return status;
      } catch (...) {
        return curf::failure(curf::StatusCode::internal, "fake timeline: exception");
      }
    }

    curf::Status transmissions(curf::Epoch t0,
                               curf::Epoch t1,
                               curf::Epoch epoch,
                               curf::TransmitSlice& out) const noexcept override {
      std::vector<std::size_t> rows;
      const double begin = seconds_from(t0) * -1.0, end = seconds_from(t1) * -1.0;
      for (std::size_t w = 0; w < receive_s_.size(); ++w)
        if (receive_s_[w] >= begin && receive_s_[w] < end) rows.push_back(w);
      return fill_transmissions(rows, epoch, out);
    }

   private:
    std::int64_t windows_count() const { return static_cast<std::int64_t>(receive_s_.size()); }

    // Seconds from `epoch` to kCollectionEpochNs (add to a collection time to refer it to epoch).
    static double seconds_from(curf::Epoch epoch) {
      return static_cast<double>(kCollectionEpochNs - epoch.gps_ns) * 1e-9;
    }

    static std::vector<double> unit_quaternions(std::size_t n) {
      std::vector<double> q(4 * n, 0.0);
      for (std::size_t i = 0; i < n; ++i) q[4 * i] = 1.0;
      return q;
    }

    curf::Status fill_transmissions(const std::vector<std::size_t>& rows,
                                    curf::Epoch epoch,
                                    curf::TransmitSlice& out) const noexcept {
      try {
        if (out.count < static_cast<std::int32_t>(rows.size()))
          return curf::failure(curf::StatusCode::work_limit,
                               "fake timeline: transmit capacity too small");
        const std::size_t n = rows.size();
        std::vector<std::int64_t> ids(n);
        std::vector<double> times(n), carrier(n, 1e10), power(n, 1.0);
        for (std::size_t i = 0; i < n; ++i) {
          ids[i] = 1000 + static_cast<std::int64_t>(rows[i]);
          times[i] = seconds_from(epoch) + receive_s_[rows[i]];
        }
        out.count = static_cast<std::int32_t>(n);
        const std::vector<std::uint32_t> transmitter(n, 7), zeros(n, 0), phase(n, 1);
        curf::Status status = put(out.transmission_id, ids);
        if (curf::is_ok(status)) status = put(out.transmitter_id, transmitter);
        if (curf::is_ok(status)) status = put(out.kind, std::vector<std::uint32_t>(n, 0));
        if (curf::is_ok(status)) status = put(out.TxTime, times);
        if (curf::is_ok(status)) status = put_zeros(out.TxPos);
        if (curf::is_ok(status)) status = put_zeros(out.TxVel);
        if (curf::is_ok(status)) status = put(out.TxAtt, unit_quaternions(n));
        if (curf::is_ok(status)) status = put(out.tx_config_id, zeros);
        if (curf::is_ok(status)) status = put(out.waveform_id, zeros);
        if (curf::is_ok(status)) status = put(out.beam_cmd_id, zeros);
        if (curf::is_ok(status)) status = put(out.tx_pattern_id, zeros);
        if (curf::is_ok(status)) status = put(out.tx_phase_ref_id, phase);
        if (curf::is_ok(status)) status = put(out.carrier_hz, carrier);
        if (curf::is_ok(status)) status = put(out.peak_power_w, power);
        return status;
      } catch (...) {
        return curf::failure(curf::StatusCode::internal, "fake timeline: exception");
      }
    }

    std::vector<double> receive_s_;
    bool open_ended_;
  };

  // ---- Environments ----

  // A sea that is not a layer and supports nothing (only identity matters).
  class FakeSea final : public curf::IEnvironmentModel {
   public:
    curf::ModelInfo info() const noexcept override {
      return {"wake_test.sea",
              "IEnvironmentModel",
              1,
              0,
              curf::kEnvElevation,
              curf::ReusePolicy::immutable_model};
    }
    curf::Status prepare(const curf::RunContext&) noexcept override { return curf::success(); }
    std::uint32_t fields() const noexcept override { return curf::kEnvElevation; }
    curf::Status reserve_samples(const curf::EnvSampleCapacity&,
                                 const curf::ExecCtx&) noexcept override {
      return unsupported();
    }
    curf::Status sample(std::uint32_t,
                        curf::Epoch,
                        const curf::TensorView&,
                        const curf::TensorView&,
                        const curf::TensorView&,
                        const curf::TensorView&,
                        const curf::EnvSampleOptions&,
                        curf::TensorView,
                        const curf::ExecCtx&) const noexcept override {
      return unsupported();
    }
    curf::Status grid(curf::EnvField,
                      const curf::GridSpec&,
                      curf::Epoch,
                      double,
                      curf::TensorView,
                      const curf::ExecCtx&) const noexcept override {
      return unsupported();
    }
    curf::Status spectral_moments(const curf::SpectralBand&,
                                  curf::TensorView,
                                  const curf::ExecCtx&) const noexcept override {
      return unsupported();
    }

   private:
    static curf::Status unsupported() {
      return curf::failure(curf::StatusCode::not_supported, "fake sea");
    }
  };

  // A layer over a base environment that changes nothing: every call goes to the base.
  class FakeLayer final : public curf::IEnvironmentModel,
                          public curf::IEnvironmentLayer,
                          public curf::IWaveComponents {
   public:
    explicit FakeLayer(curf::IEnvironmentModel* base) : base_(base) {}

    curf::ModelInfo info() const noexcept override {
      return {"wake_test.layer",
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

    std::uint32_t fields() const noexcept override { return base_ ? base_->fields() : 0u; }
    curf::Status reserve_samples(const curf::EnvSampleCapacity& capacity,
                                 const curf::ExecCtx& context) noexcept override {
      return base_ ? base_->reserve_samples(capacity, context) : unbound();
    }
    curf::Status sample(std::uint32_t fields,
                        curf::Epoch epoch,
                        const curf::TensorView& points,
                        const curf::TensorView& anchor,
                        const curf::TensorView& times,
                        const curf::TensorView& time_index,
                        const curf::EnvSampleOptions& options,
                        curf::TensorView out,
                        const curf::ExecCtx& context) const noexcept override {
      return base_ ? base_->sample(fields,
                                   epoch,
                                   points,
                                   anchor,
                                   times,
                                   time_index,
                                   options,
                                   out,
                                   context)
                   : unbound();
    }
    curf::Status grid(curf::EnvField field,
                      const curf::GridSpec& grid_spec,
                      curf::Epoch epoch,
                      double t_s,
                      curf::TensorView out,
                      const curf::ExecCtx& context) const noexcept override {
      return base_ ? base_->grid(field, grid_spec, epoch, t_s, out, context) : unbound();
    }
    curf::Status spectral_moments(const curf::SpectralBand& band,
                                  curf::TensorView out,
                                  const curf::ExecCtx& context) const noexcept override {
      return base_ ? base_->spectral_moments(band, out, context) : unbound();
    }

    curf::Epoch wave_epoch() const noexcept override {
      const auto* waves = dynamic_cast<const curf::IWaveComponents*>(base_);
      return waves ? waves->wave_epoch() : curf::Epoch{0};
    }
    curf::Status wave_components(const curf::SpectralBand& band,
                                 curf::WaveComponent* out,
                                 std::int64_t capacity,
                                 std::int64_t& count) const noexcept override {
      const auto* waves = dynamic_cast<const curf::IWaveComponents*>(base_);
      return waves ? waves->wave_components(band, out, capacity, count)
                   : curf::failure(curf::StatusCode::not_supported,
                                   "fake layer: the base lists no waves");
    }

   private:
    static curf::Status unbound() {
      return curf::failure(curf::StatusCode::invalid_argument, "fake layer: no base");
    }

    curf::IEnvironmentModel* base_;
  };

  // ---- Bindings ----

  // Slot -> models, as the composer passes them (a repeated slot has one entry per model).
  class Bindings {
   public:
    void add(std::uint32_t slot, curf::IModel* model) {
      if (model != nullptr) entries_.push_back({slot, model});
    }
    curf::ModelBindings view() const {
      curf::ModelBindings bindings;
      bindings.data = entries_.data();
      bindings.count = entries_.size();
      return bindings;
    }

   private:
    std::vector<curf::ModelBinding> entries_;
  };

}  // namespace wake_test
