# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Tests of the ocean-surface plugin: sea inputs and presets against the reference table, the
# spectrum and spreading against independent quadrature, the cascade plan rules, plugin
# introspection through curf-run, one realized tile evolved on the host and the GPU, the
# choppy surface over the cascade, the model, and the second-order kernels and low-rank
# correction. The physics is described in docs/explanation/simulation/physics/ocean-surface.md.

function(_ocean_surface_test_executable target)
  add_executable(${target} ${ARGN})
  target_link_libraries(${target} PRIVATE cuRF::ocean_surface_core)
  target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  set_target_properties(${target} PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
endfunction()

# Sea inputs: presets, defaults, overrides and the range check of every field (host).
_ocean_surface_test_executable(curf_ocean_surface_inputs_test inputs_test.cpp)
foreach(check IN ITEMS
    presets_match_reference_table
    defaults
    presets_resolve
    overrides_apply
    direction_wraps
    pass_through
    rejects_sea_state
    rejects_hs
    rejects_tp
    rejects_gamma
    rejects_spreading_s_max
    rejects_wind_speed
    rejects_direction
    rejects_current
    rejects_choppiness
    rejects_mean_level
    rejects_region_extent
    rejects_region_spacing
    rejects_region_center
    rejects_cascade_tile
    rejects_second_order_rank)
  add_test(NAME ocean_surface.inputs.${check} COMMAND curf_ocean_surface_inputs_test ${check})
  set_tests_properties(ocean_surface.inputs.${check} PROPERTIES TIMEOUT 60 LABELS ocean_surface)
endforeach()

# The plugin loads in curf-run, lists curf.ocean_surface.sea as a model, and describes
# its interface and parameter schema. Both checks require a zero exit.
add_test(NAME ocean_surface.plugin.lists_model
  COMMAND ${CMAKE_COMMAND}
    "-DACTION=list"
    "-DRUNNER=$<TARGET_FILE:curf_run>"
    "-DPLUGIN=$<TARGET_FILE:curf_ocean_surface_plugin>"
    "-DMODEL=curf.ocean_surface.sea"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/../support/check_describe.cmake")
set_tests_properties(ocean_surface.plugin.lists_model PROPERTIES
  RESOURCE_LOCK curf_gpu TIMEOUT 60 LABELS ocean_surface)

# Every parameter key of the sea model (docs/reference/simulation/plugins/ocean_surface.md), including
# second_order, must appear in the schema.
set(_ocean_surface_schema_keys
  "epoch_gps_ns,seed,sea_state,direction_deg,current_mps,choppiness,mean_level_m,overrides,hs_m,tp_s,gamma,spreading_s_max,wind_speed_mps,region,center_m,extent_m,spacing_m,cascade,second_order,enabled,rank")
add_test(NAME ocean_surface.plugin.describes_model
  COMMAND ${CMAKE_COMMAND}
    "-DACTION=describe"
    "-DRUNNER=$<TARGET_FILE:curf_run>"
    "-DPLUGIN=$<TARGET_FILE:curf_ocean_surface_plugin>"
    "-DMODEL=curf.ocean_surface.sea"
    "-DKEYS=${_ocean_surface_schema_keys}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/../support/check_describe.cmake")
set_tests_properties(ocean_surface.plugin.describes_model PROPERTIES
  RESOURCE_LOCK curf_gpu TIMEOUT 60 LABELS ocean_surface)

# Spectrum, spreading, band limits and the cascade plan (host).
_ocean_surface_test_executable(curf_ocean_surface_spectrum_test spectrum_test.cpp)
foreach(check IN ITEMS
    reference_quadrature
    normalization
    integral_equals_m0
    shape_matches_jonswap
    peak_at_peak_frequency
    spreading_exponent
    spreading_normalized
    spreading_matches_formula
    spreading_large_s
    wavenumber_density_formula
    wavenumber_density_integral
    band_limits
    band_limits_rejects_coarse_raster)
  add_test(NAME ocean_surface.spectrum.${check}
    COMMAND curf_ocean_surface_spectrum_test ${check})
  set_tests_properties(ocean_surface.spectrum.${check} PROPERTIES TIMEOUT 300 LABELS ocean_surface)
endforeach()

_ocean_surface_test_executable(curf_ocean_surface_cascade_test cascade_test.cpp)
foreach(check IN ITEMS
    auto_sea_state_0
    auto_sea_state_1
    auto_sea_state_3
    auto_sea_state_5
    auto_sea_state_7
    auto_sea_state_9
    explicit_valid
    explicit_rejects_aliasing
    explicit_rejects_overlap
    explicit_rejects_gap
    explicit_rejects_undersampled
    explicit_rejects_integer_ratio
    explicit_rejects_small_coarse_tile
    explicit_rejects_five_tiles
    explicit_rejects_bad_tile
    explicit_rejects_increasing_sizes
    explicit_rejects_high_edge
    explicit_rejects_empty_band)
  add_test(NAME ocean_surface.cascade.${check}
    COMMAND curf_ocean_surface_cascade_test ${check})
  set_tests_properties(ocean_surface.cascade.${check} PROPERTIES TIMEOUT 900 LABELS ocean_surface)
endforeach()

# One tile realized from the spectrum (host) and evolved in time: the FP64 host reference and
# the FP32 GPU evaluator.
_ocean_surface_test_executable(curf_ocean_surface_realization_test realization_test.cpp)
foreach(check IN ITEMS
    reference_statistics
    band_membership
    deterministic
    shared_bins_across_n
    draw_independent_of_tile_and_sea
    draw_keying
    power_normalization
    draw_statistics)
  add_test(NAME ocean_surface.realization.${check}
    COMMAND curf_ocean_surface_realization_test ${check})
  set_tests_properties(ocean_surface.realization.${check} PROPERTIES
    TIMEOUT 300 LABELS ocean_surface)
endforeach()

_ocean_surface_test_executable(curf_ocean_surface_evolution_test evolution_test.cpp
  tile_fields_reference.cpp)
target_link_libraries(curf_ocean_surface_evolution_test PRIVATE cuRF::internal)
# The tests' own analysis transform (cuFFT R2C) measures the evaluator's fields.
if(TARGET CUDA::cufft)
  target_link_libraries(curf_ocean_surface_evolution_test PRIVATE CUDA::cufft)
endif()
foreach(check IN ITEMS
    sparse_host
    time_derivatives_host
    variance_constant_host)
  add_test(NAME ocean_surface.evolution.${check}
    COMMAND curf_ocean_surface_evolution_test ${check})
  set_tests_properties(ocean_surface.evolution.${check} PROPERTIES
    TIMEOUT 300 LABELS ocean_surface)
endforeach()
foreach(check IN ITEMS
    reference_forward_transform
    sparse_gpu
    gpu_matches_host
    variance_constant_gpu
    phase_speed
    phase_speed_current
    ensemble_variance
    ensemble_spectrum
    crest_sharpening
    deterministic_gpu
    error_paths
    excluded_bins_ignored
    device_memory)
  add_test(NAME ocean_surface.evolution.${check}
    COMMAND curf_ocean_surface_evolution_test ${check})
  set_tests_properties(ocean_surface.evolution.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 300 LABELS ocean_surface)
endforeach()
# N 1024 and the automatic coarse tile (N up to 2048) through the FP64 host FFT.
add_test(NAME ocean_surface.evolution.gpu_matches_host_large
  COMMAND curf_ocean_surface_evolution_test gpu_matches_host_large)
set_tests_properties(ocean_surface.evolution.gpu_matches_host_large PROPERTIES
  RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS ocean_surface)

# The choppy surface evaluated at Eulerian query points over the cascade (GPU), against an
# FP64 interpolation and inversion written in the tests, the exact modal sum and closed-form
# statistics.
_ocean_surface_test_executable(curf_ocean_surface_surface_test surface_test.cpp)
foreach(check IN ITEMS
    linear_limit
    node_values
    choppy_matches_reference
    inversion
    interpolation_accuracy
    fold_over
    steep_inversion
    moments
    points_match_grid
    windowed_matches_one_shot)
  add_test(NAME ocean_surface.surface.${check}
    COMMAND curf_ocean_surface_surface_test ${check})
  set_tests_properties(ocean_surface.surface.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 300 LABELS ocean_surface)
endforeach()

_ocean_surface_test_executable(curf_ocean_surface_cascade_surface_test cascade_surface_test.cpp
  label_exact.cpp tile_fields_reference.cpp)
target_link_libraries(curf_ocean_surface_cascade_surface_test PRIVATE cuRF::internal)
foreach(check IN ITEMS
    label_exact_oracle
    coarse_no_repeat)
  add_test(NAME ocean_surface.cascade_surface.${check}
    COMMAND curf_ocean_surface_cascade_surface_test ${check})
  set_tests_properties(ocean_surface.cascade_surface.${check} PROPERTIES
    TIMEOUT 900 LABELS ocean_surface)
endforeach()
foreach(check IN ITEMS
    matches_exact_sum
    seams
    repetition
    performance)
  add_test(NAME ocean_surface.cascade_surface.${check}
    COMMAND curf_ocean_surface_cascade_surface_test ${check})
  set_tests_properties(ocean_surface.cascade_surface.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 300 LABELS ocean_surface)
endforeach()

# The curf.ocean_surface.sea model made by the built plug-in's registered factory from
# YAML parameters: rejections, grid() against SeaSurface, sample() against grid() and the exact
# modal sum, block-epoch changes, tensor validation and the wind-speed log; then a small pipeline
# through curf-run (--validate and a run).
_ocean_surface_test_executable(curf_ocean_surface_model_test model_test.cpp)
target_link_libraries(curf_ocean_surface_model_test PRIVATE cuRF::runtime)
add_dependencies(curf_ocean_surface_model_test curf_ocean_surface_plugin)
foreach(check IN ITEMS
    factory
    grid_matches_surface
    sample_matches_grid
    exact_sum
    exact_sum_choppy
    epoch_invariance
    tensor_validation
    memory_cap
    buffer_growth
    defaults
    automatic_cascade
    wind_log)
  add_test(NAME ocean_surface.model.${check}
    COMMAND curf_ocean_surface_model_test ${check}
      "$<TARGET_FILE:curf_ocean_surface_plugin>")
  set_tests_properties(ocean_surface.model.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS ocean_surface)
endforeach()

foreach(action IN ITEMS validate run)
  add_test(NAME ocean_surface.model.smoke_${action}
    COMMAND ${CMAKE_COMMAND}
      "-DACTION=${action}"
      "-DRUNNER=$<TARGET_FILE:curf_run>"
      "-DPLUGIN=$<TARGET_FILE:curf_ocean_surface_plugin>"
      "-DCONFIG=${CMAKE_CURRENT_SOURCE_DIR}/model_smoke.yaml"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/check_smoke.cmake")
  set_tests_properties(ocean_surface.model.smoke_${action} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 300 LABELS ocean_surface)
endforeach()

# The second-order kernels (second_order/bound_kernels.hpp) and the FP64 oracles
# of bound_exact.hpp against transcriptions and limits written in the tests (host),
# and the low-rank correction (second_order/low_rank.hpp) and the surface composed with it
# against an exact FP64 composition, the expansion's truncation and cumulant formulas (GPU).
_ocean_surface_test_executable(curf_ocean_surface_bound_waves_test bound_waves_test.cpp
  bound_exact.cpp)
foreach(check IN ITEMS
    kernels_limits
    exact_oracle
    single_wave_choppy_oracle)
  add_test(NAME ocean_surface.bound_waves.${check}
    COMMAND curf_ocean_surface_bound_waves_test ${check})
  set_tests_properties(ocean_surface.bound_waves.${check} PROPERTIES
    TIMEOUT 300 LABELS ocean_surface)
endforeach()

_ocean_surface_test_executable(curf_ocean_surface_low_rank_test low_rank_test.cpp
  low_rank_oracle_test.cpp
  low_rank_expansion_test.cpp
  low_rank_ensemble_test.cpp
  low_rank_slope_variance_test.cpp
  low_rank_contract_test.cpp)
foreach(check IN ITEMS
    oracle
    truncation
    expansion
    slope_variance
    slope_variance_c05
    slope_variance_c0
    slope_variance_broad_c0
    kernel_reproduction
    determinism
    error_paths)
  add_test(NAME ocean_surface.low_rank.${check}
    COMMAND curf_ocean_surface_low_rank_test ${check})
  set_tests_properties(ocean_surface.low_rank.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS ocean_surface)
endforeach()
# The 16-seed ensembles create 48 surfaces each.
foreach(check IN ITEMS
    skewness
    mean_level)
  add_test(NAME ocean_surface.low_rank.${check}
    COMMAND curf_ocean_surface_low_rank_test ${check})
  set_tests_properties(ocean_surface.low_rank.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 1200 LABELS ocean_surface)
endforeach()

# The device-only sampling contract of the sea model made by the built plug-in: the
# displacement, Jacobian and velocity divergence against an FP64 spline-read modal sum, the wind,
# column packing, the band limit (bitwise against a sea realized without the cut bins, across the
# cascade, and the second-order skewness of the band-limited sea), graph capture without host
# work, determinism and the capacity errors.
_ocean_surface_test_executable(curf_ocean_surface_sampling_test sampling_test.cpp
  sampling_fields_test.cpp
  sampling_band_limit_test.cpp
  sampling_capture_test.cpp
  sampling_errors_test.cpp)
target_link_libraries(curf_ocean_surface_sampling_test PRIVATE cuRF::runtime)
add_dependencies(curf_ocean_surface_sampling_test curf_ocean_surface_plugin)
foreach(check IN ITEMS
    new_fields_c0
    new_fields_c1
    wind_velocity
    multi_field_columns
    band_limit_bitwise
    band_limit_cascade
    invalid_device_inputs
    capture
    determinism
    capacity_errors)
  add_test(NAME ocean_surface.sampling.${check}
    COMMAND curf_ocean_surface_sampling_test ${check}
      "$<TARGET_FILE:curf_ocean_surface_plugin>")
  set_tests_properties(ocean_surface.sampling.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS ocean_surface)
endforeach()
# 16-seed ensembles: 3 models of a 512^2 tile per seed (skewness), 1 of 128^2 (mean level).
foreach(check IN ITEMS band_limit_skewness band_limit_mean_level)
  add_test(NAME ocean_surface.sampling.${check}
    COMMAND curf_ocean_surface_sampling_test ${check}
      "$<TARGET_FILE:curf_ocean_surface_plugin>")
  set_tests_properties(ocean_surface.sampling.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 1800 LABELS ocean_surface)
endforeach()

# The model's spectral_moments() against an independent 1-D quadrature of the sea's expected
# spectrum.
_ocean_surface_test_executable(curf_ocean_surface_spectral_moments_test spectral_moments_test.cpp)
target_link_libraries(curf_ocean_surface_spectral_moments_test PRIVATE cuRF::runtime)
add_dependencies(curf_ocean_surface_spectral_moments_test curf_ocean_surface_plugin)
foreach(check IN ITEMS
    matches_quadrature
    error_paths)
  add_test(NAME ocean_surface.spectral_moments.${check}
    COMMAND curf_ocean_surface_spectral_moments_test ${check}
      "$<TARGET_FILE:curf_ocean_surface_plugin>")
  set_tests_properties(ocean_surface.spectral_moments.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS ocean_surface)
endforeach()
