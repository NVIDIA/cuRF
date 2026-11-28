// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// The device evaluation behind IPointScene::evaluate and the device
// IRcsModel::sample against the host reference arithmetic:
// - states_match_host: launch_point_states equals the point scene's host
//   placement (x0 + t u; on a body p + R x and v + w x (R x) + R u) bit for bit,
//   for scene-frame and body-bound rows.
// - trajectory_states_match_host: launch_trajectory_states equals trajectory_state on the
//   host bit for bit, at exact knots (first, inner, last) and between knots.
// - swerling_matches_host: launch_swerling equals nominal * swerling_power on
//   the host within 2 ulp (the device logarithm may round differently), and
//   exactly for fixed or zero RCS.
// - swerling_split_matches: swerling_draw(swerling_key(...)) is swerling_power
//   bit for bit on the host.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <curf/core/status.hpp>
#include <curf/simulation/scene/swerling.hpp>
#include <limits>
#include <random>
#include <vector>

#include "radio/rigid_motion.hpp"
#include "scene/point_kernels.hpp"

namespace {
  using namespace curf;
  using namespace curf::scene::detail;

  int fail(const char* message) {
    std::fprintf(stderr, "FAIL: %s\n", message);
    return 1;
  }

  template <class T>
  T* device_copy(const std::vector<T>& host) {
    T* device = nullptr;
    if (cudaMalloc(&device, host.size() * sizeof(T)) != cudaSuccess) return nullptr;
    cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice);
    return device;
  }

  // The point scene's host placement (scene/point_scene.cpp, placed()).
  void host_state(const DevicePointRow& row, double elapsed, const DevicePose* pose, double* out) {
    rigid::Vec3 position{}, velocity{};
    for (int d = 0; d < 3; ++d) {
      position[d] = row.position[d];
      velocity[d] = row.velocity[d];
      position[d] += elapsed * velocity[d];
    }
    if (row.body >= 0) {
      const rigid::Quat attitude{pose->attitude[0],
                                 pose->attitude[1],
                                 pose->attitude[2],
                                 pose->attitude[3]};
      const rigid::Vec3 lever = rigid::rotate(attitude, position);
      const rigid::Vec3 carried = rigid::rotate(attitude, velocity);
      const rigid::Vec3 rate{pose->angular_velocity[0],
                             pose->angular_velocity[1],
                             pose->angular_velocity[2]};
      const rigid::Vec3 spin = rigid::cross(rate, lever);
      for (int d = 0; d < 3; ++d) {
        position[d] = pose->position[d] + lever[d];
        velocity[d] = pose->velocity[d] + spin[d] + carried[d];
      }
    }
    for (int d = 0; d < 3; ++d) {
      out[d] = position[d];
      out[3 + d] = velocity[d];
    }
  }

  int states_match_host() {
    std::mt19937_64 random(5);
    std::uniform_real_distribution<double> position(-2e4, 2e4), speed(-300, 300), unit(-1, 1);
    constexpr std::size_t count = 500, times = 40, bodies = 3;
    std::vector<DevicePointRow> rows(count);
    for (std::size_t i = 0; i < count; ++i) {
      for (int d = 0; d < 3; ++d) {
        rows[i].position[d] = position(random);
        rows[i].velocity[d] = speed(random);
      }
      rows[i].body = static_cast<std::int32_t>(i % (bodies + 1)) - 1;
    }
    std::vector<double> elapsed(times);
    std::vector<DevicePose> poses(times * bodies);
    for (std::size_t t = 0; t < times; ++t) {
      elapsed[t] = 1.4e9 + 0.000731 * double(t) + 1e-7 * unit(random);
      for (std::size_t b = 0; b < bodies; ++b) {
        DevicePose& pose = poses[t * bodies + b];
        rigid::Quat q{unit(random), unit(random), unit(random), unit(random)};
        rigid::normalize(q);
        for (int d = 0; d < 3; ++d) {
          pose.position[d] = position(random);
          pose.velocity[d] = speed(random);
          pose.angular_velocity[d] = 0.2 * unit(random);
        }
        for (int d = 0; d < 4; ++d) pose.attitude[d] = q[d];
      }
    }
    DevicePointRow* d_rows = device_copy(rows);
    double* d_elapsed = device_copy(elapsed);
    DevicePose* d_poses = device_copy(poses);
    double* d_state = nullptr;
    if (!d_rows || !d_elapsed || !d_poses ||
        cudaMalloc(&d_state, times * count * 6 * sizeof(double)) != cudaSuccess)
      return fail("device allocation failed");
    const Status status =
        launch_point_states(d_rows, count, d_elapsed, d_poses, bodies, times, d_state, nullptr);
    if (!is_ok(status)) return fail("launch failed");
    std::vector<double> device(times * count * 6);
    if (cudaMemcpy(device.data(),
                   d_state,
                   device.size() * sizeof(double),
                   cudaMemcpyDeviceToHost) != cudaSuccess)
      return fail("readback failed");
    for (std::size_t t = 0; t < times; ++t)
      for (std::size_t i = 0; i < count; ++i) {
        double host[6];
        const DevicePose* pose = rows[i].body >= 0 ? &poses[t * bodies + rows[i].body] : nullptr;
        host_state(rows[i], elapsed[t], pose, host);
        if (std::memcmp(host, &device[6 * (t * count + i)], sizeof(host)))
          return fail("device state differs from the host placement");
      }
    cudaFree(d_rows);
    cudaFree(d_elapsed);
    cudaFree(d_poses);
    cudaFree(d_state);
    return 0;
  }

  // launch_trajectory_states against trajectory_state on the host, bit for bit: rows of
  // `stride` reserved knots, of which `knots` are used, at located times that are exact
  // knots (the first, inner ones and the last) and interval fractions including 0 and 1.
  int trajectory_states_match_host() {
    std::mt19937_64 random(11);
    std::uniform_real_distribution<double> position(-2e4, 2e4), speed(-300, 300), unit(0, 1);
    constexpr std::size_t count = 300, stride = 24, knots = 17, times = 64;
    std::vector<DeviceKnot> table(count * 2 * stride, DeviceKnot{-7.0, -7.0, -7.0});
    for (std::size_t i = 0; i < count; ++i)
      for (std::size_t k = 0; k < knots; ++k)
        for (int d = 0; d < 3; ++d) {
          table[i * 2 * stride + k][d] = position(random);
          table[i * 2 * stride + stride + k][d] = speed(random);
        }
    std::vector<DeviceKnotTime> located(times);
    for (std::size_t t = 0; t < times; ++t) {
      DeviceKnotTime& at = located[t];
      at.knot = static_cast<std::int32_t>(t % (knots - 1));
      at.interval_s = 1e-4 + 0.05 * unit(random);
      at.fraction = t % 7 == 3 ? 0.0 : t % 7 == 5 ? 1.0 : unit(random);
      at.exact = t % 5 == 0;
      if (t == 0 || t == times - 1) at = {0.0, 0.0, t ? std::int32_t(knots - 1) : 0, 1};
    }
    DeviceKnot* d_table = device_copy(table);
    DeviceKnotTime* d_located = device_copy(located);
    double* d_state = nullptr;
    if (!d_table || !d_located ||
        cudaMalloc(&d_state, times * count * 6 * sizeof(double)) != cudaSuccess)
      return fail("device allocation failed");
    if (!is_ok(
            launch_trajectory_states(d_table, stride, count, d_located, times, d_state, nullptr)))
      return fail("launch failed");
    std::vector<double> device(times * count * 6);
    if (cudaMemcpy(device.data(),
                   d_state,
                   device.size() * sizeof(double),
                   cudaMemcpyDeviceToHost) != cudaSuccess)
      return fail("readback failed");
    for (std::size_t t = 0; t < times; ++t)
      for (std::size_t i = 0; i < count; ++i) {
        double host[6];
        trajectory_state(&table[i * 2 * stride], stride, located[t], host, host + 3);
        if (std::memcmp(host, &device[6 * (t * count + i)], sizeof(host)))
          return fail("device trajectory state differs from the host");
        if (located[t].exact &&
            std::memcmp(host, table[i * 2 * stride + std::size_t(located[t].knot)].data(), 24))
          return fail("an exact knot does not return its knot row");
      }
    cudaFree(d_table);
    cudaFree(d_located);
    cudaFree(d_state);
    std::printf("trajectory states: %zu times x %zu rows equal the host bit for bit\n",
                times,
                count);
    return 0;
  }

  int swerling_matches_host() {
    const RngKey root = rng::make_key(42, 7, 0);
    std::mt19937_64 random(9);
    constexpr std::size_t count = 2000, times = 64;
    std::vector<DeviceSwerling> targets(count);
    std::vector<std::uint64_t> ids(count);
    for (std::size_t i = 0; i < count; ++i) {
      const unsigned model = static_cast<unsigned>(i % 5);
      ids[i] = 1000 + random() % 100000;
      const double nominal = i % 17 == 0 ? 0.0 : std::ldexp(1.0 + double(random() % 1000), -3);
      targets[i] = {model ? scene::swerling_key(root, 1, ids[i], model, 77) : RngKey{},
                    nominal,
                    model};
    }
    std::vector<std::int64_t> transmissions(times);
    for (std::size_t t = 0; t < times; ++t) transmissions[t] = 5000 + std::int64_t(t) * 3;
    DeviceSwerling* d_targets = device_copy(targets);
    std::int64_t* d_tx = device_copy(transmissions);
    double* d_rcs = nullptr;
    if (!d_targets || !d_tx || cudaMalloc(&d_rcs, count * times * sizeof(double)) != cudaSuccess)
      return fail("device allocation failed");
    if (!is_ok(launch_swerling(d_targets, count, d_tx, times, d_rcs, nullptr)))
      return fail("launch failed");
    std::vector<double> device(count * times);
    if (cudaMemcpy(device.data(), d_rcs, device.size() * sizeof(double), cudaMemcpyDeviceToHost) !=
        cudaSuccess)
      return fail("readback failed");
    long exact = 0, close = 0;
    for (std::size_t t = 0; t < times; ++t)
      for (std::size_t i = 0; i < count; ++i) {
        const DeviceSwerling& target = targets[i];
        const double host =
            target.model == 0 || target.nominal_rcs_sqm == 0
                ? target.nominal_rcs_sqm
                : target.nominal_rcs_sqm *
                      scene::swerling_power(root, 1, ids[i], target.model, 77, transmissions[t]);
        const double value = device[t * count + i];
        if (value == host) {
          ++exact;
          continue;
        }
        if (target.model == 0 || target.nominal_rcs_sqm == 0)
          return fail("fixed or zero RCS differs from the host");
        if (std::fabs(value - host) >
            2 * std::ldexp(std::numeric_limits<double>::epsilon(), std::ilogb(host)))
          return fail("device Swerling draw is more than 2 ulp from the host");
        ++close;
      }
    std::printf("exact %ld, within 2 ulp %ld\n", exact, close);
    cudaFree(d_targets);
    cudaFree(d_tx);
    cudaFree(d_rcs);
    return 0;
  }

  int swerling_split_matches() {
    const RngKey root = rng::make_key(3, 1, 4);
    for (unsigned model = 1; model <= 4; ++model)
      for (std::uint64_t id = 1; id < 400; ++id)
        for (std::int64_t tx = 0; tx < 20; ++tx) {
          const double whole = scene::swerling_power(root, 1, id, model, 9, tx);
          const double split =
              scene::swerling_draw(scene::swerling_key(root, 1, id, model, 9), model, tx);
          if (std::memcmp(&whole, &split, sizeof(double)))
            return fail("swerling_draw(swerling_key) differs from swerling_power");
        }
    return 0;
  }
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return fail("usage: curf_point_device_test CHECK");
  const char* check = argv[1];
  if (!std::strcmp(check, "states_match_host")) return states_match_host();
  if (!std::strcmp(check, "trajectory_states_match_host")) return trajectory_states_match_host();
  if (!std::strcmp(check, "swerling_matches_host")) return swerling_matches_host();
  if (!std::strcmp(check, "swerling_split_matches")) return swerling_split_matches();
  return fail("unknown check");
}
