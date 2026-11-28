# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Every production plug-in package is built; each uses the public SDK plugin
# ABI. A plug-in whose library another plug-in links comes first.
add_subdirectory(simulation)
add_subdirectory(dsp_fmcw_fft)
add_subdirectory(dsp_mti)
add_subdirectory(dsp_cfar)
add_subdirectory(dsp_beamforming)
add_subdirectory(dsp_pc_rd)
add_subdirectory(dsp_cluster)
add_subdirectory(signal_io)
add_subdirectory(complex_scene)
add_subdirectory(land_clutter)
add_subdirectory(ocean_surface)
add_subdirectory(sea_clutter)
add_subdirectory(terrain)
add_subdirectory(wake)
# Optional receiver hardware effects (STC, filter, ADC); nothing links it.
if(CURF_BUILD_RECEIVER_HW)
  add_subdirectory(receiver_hw)
endif()
