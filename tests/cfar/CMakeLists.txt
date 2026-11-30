# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# curf.dsp_cfar.cfar: the false-alarm probability range (host composition calls) and the
# convolution of a map smaller than its training window (GPU).
add_executable(curf_cfar_pfa_range_test pfa_range.cpp)
target_link_libraries(curf_cfar_pfa_range_test PRIVATE
  curf_dsp_cfar_stage cuRF::runtime cuRF::config)
target_compile_options(curf_cfar_pfa_range_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME cfar.pfa_range COMMAND curf_cfar_pfa_range_test)
set_tests_properties(cfar.pfa_range PROPERTIES LABELS "cfar;host" TIMEOUT 60)

add_executable(curf_cfar_swapped_window_test swapped_window.cpp)
target_link_libraries(curf_cfar_swapped_window_test PRIVATE cuRF::dsp cuRF::common)
target_compile_options(curf_cfar_swapped_window_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME cfar.swapped_window COMMAND curf_cfar_swapped_window_test)
set_tests_properties(cfar.swapped_window PROPERTIES LABELS "cfar;gpu" RESOURCE_LOCK curf_gpu TIMEOUT 60)
