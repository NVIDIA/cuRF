# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(curf_mti_stage_test execute.cpp)
target_compile_features(curf_mti_stage_test PRIVATE cxx_std_20)
target_include_directories(curf_mti_stage_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
target_link_libraries(curf_mti_stage_test PRIVATE curf_dsp_mti_stage cuRF::config CUDA::cudart)
add_test(NAME mti.execute COMMAND curf_mti_stage_test)
set_tests_properties(mti.execute PROPERTIES LABELS "executor;gpu" RESOURCE_LOCK curf_gpu TIMEOUT 60)
