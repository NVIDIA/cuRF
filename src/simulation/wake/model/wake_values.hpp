// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The parameters of curf.wake.vessels: the schema and the values read from a
 * validated configuration, with the range checks the schema cannot express.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <curf/core/constants.hpp>
#include <optional>
#include <vector>

namespace curf::wake {

  // The switches of the wake's physics; each defaults to on.
  struct WakeComponents {
    bool kelvin = true;
    bool film = true;
    bool bubbles = true;
    bool foam = true;
  };

  enum class Evaluation { per_pulse, frozen };

  // The per-vessel parameters a configuration may override, indexing
  // VesselOverrides::values.
  enum class VesselParameter : std::size_t {
    initial_width_m,    // initial Gaussian width, > 0
    diffusivity_m2_s,   // horizontal diffusivity K, >= 0
    entrainment_m_s,    // entrainment velocity w_e, >= 0
    film_source_mol_m,  // film source per track length M_f0, >= 0
    film_yield_mol_m2,  // film yield of rising bubbles Y_s, >= 0
    film_lifetime_s,    // film lifetime tau_f, > 0
    bubble_source_m,    // bubble source per track length M_b0, >= 0
    bubble_lifetime_s,  // bubble lifetime tau_b, > 0
    foam_coverage,      // stern foam coverage f_0, [0, 1]
    foam_width_m,       // stern foam width sigma_foam, > 0
    foam_lifetime_s,    // stern foam lifetime tau_foam, > 0
    // Kelvin amplitude scale of the thin-ship source, > 0; absent: the global calibration
    // kelvin::kKelvinAmplitudeScale
    kelvin_amplitude_scale,
  };
  inline constexpr std::size_t kVesselParameterCount = 12;

  // Overrides for the vessel whose bound mesh has mesh_label() == mesh_id.
  struct VesselOverrides {
    std::int64_t mesh_id = 0;
    std::array<std::optional<double>, kVesselParameterCount> values{};

    const std::optional<double>& operator[](VesselParameter parameter) const noexcept {
      return values[static_cast<std::size_t>(parameter)];
    }
  };

  // kelvin_refinement: powers of two on the Kelvin source's panel counts and history step.
  struct KelvinRefinement {
    int x = 0;  // N_x 2^x
    int z = 0;  // N_z 2^z
    int t = 0;  // dt / 2^t
  };

  // The Kelvin band cap's default, pi / 0.5 rad/m.
  inline constexpr double kDefaultKelvinCapRadM = 2.0 * kPi;

  struct WakeParameters {
    WakeComponents components{};
    std::optional<double> max_age_s;  // the cap on the history length, s
    // The film counts as faded once its Bragg contrast stays below this, dB; 0 never fades.
    double fade_threshold_db = 0.2;
    double kelvin_k_max_rad_m = kDefaultKelvinCapRadM;
    std::optional<double> kelvin_history_s;  // absent: the measured horizon
    KelvinRefinement kelvin_refinement{};
    Evaluation evaluation = Evaluation::per_pulse;
    // The frozen evaluation's reference epoch; absent means the run center.
    std::optional<std::int64_t> frozen_epoch_gps_ns;
    std::vector<VesselOverrides> vessels;
    bool diagnostics = false;
  };

}  // namespace curf::wake
