// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#if defined(_WIN32)
#if defined(CURF_IO_BUILD)
#define CURF_IO_EXPORT __declspec(dllexport)
#else
#define CURF_IO_EXPORT __declspec(dllimport)
#endif
#else
#define CURF_IO_EXPORT __attribute__((visibility("default")))
#endif
