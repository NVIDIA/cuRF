// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief YOUR FILE when the original code is C++: the call into it. Write this file whole.
 *
 * Use this in place of original/call_original.py. Include the user's header
 * (put their code in original/), read the parameters you need from the case,
 * and return the original code's scatterers for one transmission. Put every
 * unit and frame conversion here, where the user can review it. harness_io.hpp
 * does the file handling; do not copy it in here. Include the user's code,
 * never src/model.cpp: the reference must come from the original.
 *
 * Then put this one line in check/harness.txt:
 *   bash original/cpp_harness/run.sh
 * and run that command once from the project directory to write
 * check/reference.csv. run.sh compiles this file when it has changed.
 *
 * The version here is the template's placeholder model, written in C++: a
 * line of point scatterers along +x with a seeded random phase each.
 */
#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

#include "harness_io.hpp"

namespace {
  // Stands for the user's original code. In your project, delete this and
  // include the user's header instead.
  std::uint64_t splitmix64(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ull;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebull;
    return value ^ (value >> 31);
  }

  struct Point {
    double x_m, speed_m_s, rcs_sqm, phase_rad;
  };

  std::vector<Point> line_of_points(long long count,
                                    double first_range_m,
                                    double spacing_m,
                                    double speed_m_s,
                                    double rcs_sqm,
                                    std::uint64_t seed,
                                    double elapsed_s) {
    std::vector<Point> points;
    for (long long i = 0; i < count; ++i) {
      const double unit =
          static_cast<double>(splitmix64(seed + static_cast<std::uint64_t>(i)) >> 11) * 0x1.0p-53;
      points.push_back({first_range_m + static_cast<double>(i) * spacing_m + speed_m_s * elapsed_s,
                        speed_m_s,
                        rcs_sqm,
                        6.283185307179586476925286766559 * unit});
    }
    return points;
  }
}  // namespace

int main(int argc, char** argv) {
  return harness::run(
      argc,
      argv,
      [](const harness::Values& parameters, const harness::Transmission& transmission) {
        // Parameter values as check/case.yaml gives them, converted to what
        // the original code expects.
        const double elapsed_s = static_cast<double>(transmission.epoch_gps_ns -
                                                     parameters.integer("reference_epoch_gps_ns")) *
                                     1.0e-9 +
                                 transmission.time_s;
        const bool follow = parameters.integer("follow_platform") == 1;
        const std::vector<Point> points =
            line_of_points(parameters.integer("count"),
                           parameters.real("first_range_m"),
                           parameters.real("spacing_m"),
                           parameters.real("speed_m_s"),
                           parameters.real("rcs_sqm"),
                           static_cast<std::uint64_t>(parameters.integer("seed")),
                           elapsed_s);
        // The original's output converted to scene-frame meters, meters per
        // second and a complex amplitude in sqrt(m^2).
        std::vector<harness::Scatterer> scatterers;
        for (const Point& point : points) {
          harness::Scatterer scatterer{};
          scatterer.position_m[0] = point.x_m;
          scatterer.velocity_m_s[0] = point.speed_m_s;
          if (follow)
            for (int axis = 0; axis < 3; ++axis) {
              scatterer.position_m[axis] += transmission.position_m[axis];
              scatterer.velocity_m_s[axis] += transmission.velocity_m_s[axis];
            }
          scatterer.amplitude =
              std::sqrt(point.rcs_sqm) *
              std::complex<double>(std::cos(point.phase_rad), std::sin(point.phase_rad));
          scatterers.push_back(scatterer);
        }
        return scatterers;
      });
}
