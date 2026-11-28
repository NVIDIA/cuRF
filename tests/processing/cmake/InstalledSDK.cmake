# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Validate processing consumers against an installed, relocated SDK.
add_test(NAME curf.installed_sdk
    COMMAND "${Python3_EXECUTABLE}" "${cuRF_SOURCE_DIR}/tests/processing/verify_installed_sdk.py"
        --build "${cuRF_BINARY_DIR}" --source "${cuRF_SOURCE_DIR}"
        --cmake "${CMAKE_COMMAND}" --ctest "${CMAKE_CTEST_COMMAND}"
        --libdir "${CMAKE_INSTALL_LIBDIR}" --datadir "${CMAKE_INSTALL_DATADIR}"
        "--matx-package=${MatX_DIR}" "--cccl-package=${CCCL_DIR}")
set_tests_properties(curf.installed_sdk PROPERTIES RUN_SERIAL TRUE TIMEOUT 420)
