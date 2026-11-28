// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/abi.h"

/// @brief Return immutable generated contract text without inspecting caller data.
extern "C" const char* curf_contract_digest(void) { return CURF_CONTRACT_DIGEST; }
