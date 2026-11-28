// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Wake contract checks, host only, against the contract declarations:
// - bits: the wake EnvField bits are 1 << 13, 1 << 14 and 1 << 15, distinct from the
//   existing bits;
// - capacity_defaults: EnvSampleCapacity's region defaults to the whole plane
//   (-infinity, +infinity) and its time reach to 0, also when the first three members are
//   given;
// - root_environment: the chain of IEnvironmentLayer::base_environment() ends at the
//   first model that is not a layer or whose base is null; null stays null;
// - base_kinematics: IBaseKinematics is found by dynamic_cast on an IKinematics and
//   returns the bound base.
// Usage: curf_wake_contract_test <check>

#include <cmath>
#include <cstdint>
#include <curf/simulation/interfaces.hpp>
#include <functional>
#include <iostream>
#include <map>
#include <string>

#include "fakes.hpp"
#include "test_support.hpp"

namespace {

  using ocean_surface_test::CheckLog;

  // Terrain holds bits 9-12, so the wake bits are 13-15.
  static_assert(curf::kEnvFilmElasticity == (1u << 13));
  static_assert(curf::kEnvBubbleFraction == (1u << 14));
  static_assert(curf::kEnvFoamCoverage == (1u << 15));

  int bits() {
    CheckLog log("wake.contract.bits");
    constexpr std::uint32_t existing =
        curf::kEnvElevation | curf::kEnvSlope | curf::kEnvOrbitalVelocity | curf::kEnvWetness |
        curf::kEnvWindVelocity | curf::kEnvRainRate | curf::kEnvDisplacement | curf::kEnvJacobian |
        curf::kEnvVelocityDivergence | curf::kEnvLandCover | curf::kEnvCanopy |
        curf::kEnvSoilRoughness | curf::kEnvRowDirection;
    log.equal("kEnvFilmElasticity", curf::kEnvFilmElasticity, 1u << 13);
    log.equal("kEnvBubbleFraction", curf::kEnvBubbleFraction, 1u << 14);
    log.equal("kEnvFoamCoverage", curf::kEnvFoamCoverage, 1u << 15);
    log.equal("the wake field bits overlap no existing bit", existing & wake_test::kWakeBits, 0);
    log.equal("the existing bits are 0 to 12", existing, (1u << 13) - 1u);
    return log.finish();
  }

  int capacity_defaults() {
    CheckLog log("wake.contract.capacity_defaults");
    const curf::EnvSampleCapacity empty{};
    const curf::EnvSampleCapacity sized{1000, 3, curf::kEnvElevation};
    for (const auto& [name, capacity] :
         {std::pair<std::string, curf::EnvSampleCapacity>{"EnvSampleCapacity{}", empty},
          {"EnvSampleCapacity{1000, 3, elevation}", sized}}) {
      for (int axis = 0; axis < 2; ++axis) {
        const std::string suffix = "[" + std::to_string(axis) + "]";
        log.is_true(name + ": region_min_m" + suffix + " is -infinity",
                    std::isinf(capacity.region_min_m[axis]) && capacity.region_min_m[axis] < 0);
        log.is_true(name + ": region_max_m" + suffix + " is +infinity",
                    std::isinf(capacity.region_max_m[axis]) && capacity.region_max_m[axis] > 0);
      }
      log.is_true(name + ": time_before_s is 0", capacity.time_before_s == 0.0);
      log.is_true(name + ": time_after_s is 0", capacity.time_after_s == 0.0);
    }
    log.equal("max_points kept", sized.max_points, 1000);
    log.equal("max_times kept", sized.max_times, 3);
    log.equal("fields kept", sized.fields, curf::kEnvElevation);
    return log.finish();
  }

  int root_environment() {
    CheckLog log("wake.contract.root_environment");
    wake_test::FakeSea sea_a, sea_b;
    wake_test::FakeLayer over_a(&sea_a), over_over_a(&over_a), over_b(&sea_b), unbound(nullptr);
    const auto same = [&](const std::string& what,
                          const curf::IEnvironmentModel* measured,
                          const curf::IEnvironmentModel* expected) {
      log.is_true(what, measured == expected);
    };
    same("root of null is null", curf::root_environment(nullptr), nullptr);
    same("root of a sea is the sea", curf::root_environment(&sea_a), &sea_a);
    same("root of layer(A) is A", curf::root_environment(&over_a), &sea_a);
    same("root of layer(layer(A)) is A", curf::root_environment(&over_over_a), &sea_a);
    same("root of layer(B) is B", curf::root_environment(&over_b), &sea_b);
    log.is_true("layer(layer(A)) and layer(B) have different roots",
                curf::root_environment(&over_over_a) != curf::root_environment(&over_b));
    same("root of a layer without a base is the layer itself",
         curf::root_environment(&unbound),
         &unbound);
    const auto* layer = dynamic_cast<const curf::IEnvironmentLayer*>(
        static_cast<const curf::IEnvironmentModel*>(&over_over_a));
    log.is_true("IEnvironmentLayer is found by dynamic_cast on an IEnvironmentModel",
                layer != nullptr && layer->base_environment() == &over_a);
    log.is_true("a sea is not a layer",
                dynamic_cast<const curf::IEnvironmentLayer*>(
                    static_cast<const curf::IEnvironmentModel*>(&sea_a)) == nullptr);
    return log.finish();
  }

  int base_kinematics() {
    CheckLog log("wake.contract.base_kinematics");
    const wake_test::FakeKinematics base(11, wake_test::Track{});
    const wake_test::FakeSeakeeping outer(12, wake_test::Track{}, &base);
    const wake_test::FakeSeakeeping unbound(13, wake_test::Track{}, nullptr);
    const curf::IKinematics* as_kinematics = &outer;
    const auto* found = dynamic_cast<const curf::IBaseKinematics*>(as_kinematics);
    log.is_true("IBaseKinematics is found by dynamic_cast on an IKinematics", found != nullptr);
    log.is_true("base_kinematics() is the bound base",
                found != nullptr && found->base_kinematics() == &base);
    log.is_true("a plain IKinematics has no IBaseKinematics",
                dynamic_cast<const curf::IBaseKinematics*>(
                    static_cast<const curf::IKinematics*>(&base)) == nullptr);
    log.is_true("an unbound base is null", unbound.base_kinematics() == nullptr);
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"bits", bits},
      {"capacity_defaults", capacity_defaults},
      {"root_environment", root_environment},
      {"base_kinematics", base_kinematics},
  };
  const auto found = checks.find(check);
  if (found == checks.end()) {
    std::cerr << "usage: curf_wake_contract_test <check>\n";
    return 2;
  }
  return found->second();
}
