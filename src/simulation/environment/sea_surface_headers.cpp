// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Compiles the shared sea-surface headers in a host TU after diagnostics.hpp, whose
 * curf::log hides ::log for unqualified calls inside namespace curf. The headers qualify
 * their math calls; this TU keeps that from regressing.
 */
#include <curf/core/diagnostics.hpp>
#include <curf/simulation/environment/sea_surface/effective_permittivity.hpp>
#include <curf/simulation/environment/sea_surface/film_equation_of_state.hpp>
#include <curf/simulation/environment/sea_surface/marangoni_damping.hpp>
#include <curf/simulation/environment/sea_surface/sea_reflectivity.hpp>
#include <curf/simulation/environment/sea_surface/sea_water_permittivity.hpp>
#include <curf/simulation/environment/sea_surface/short_wave_spectrum.hpp>
