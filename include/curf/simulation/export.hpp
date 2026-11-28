// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Export macro of the simulation library.
 *
 * Other plug-ins read the simulation's models only through the public model
 * interfaces; the helpers that combine them (timeline rows, PD axes, array
 * geometry) live in curf/simulation/radio/processing.hpp.
 */
#pragma once

#if defined(_WIN32)
#if defined(CURF_SIMULATION_BUILD)
#define CURF_SIMULATION_EXPORT __declspec(dllexport)
#else
#define CURF_SIMULATION_EXPORT __declspec(dllimport)
#endif
#else
#define CURF_SIMULATION_EXPORT __attribute__((visibility("default")))
#endif
