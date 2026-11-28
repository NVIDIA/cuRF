// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief SDK logging to stderr.
 */
#pragma once

#include <cstdint>
#include <curf/core/status.hpp>
#include <string_view>

namespace curf {
  /** Severity of an SDK log message; `off` disables output. */
  enum class LogLevel : std::uint8_t { trace, debug, info, warning, error, off };

  /**
   * Sets the minimum level of the process-wide SDK logger, which writes to
   * stderr. A failure prints a short note to stderr instead of throwing.
   */
  CURF_CORE_EXPORT void set_log_level(LogLevel level) noexcept;
  /**
   * Writes `message` at `level` through the SDK logger; LogLevel::off writes
   * nothing. Safe to call from several threads.
   */
  CURF_CORE_EXPORT void log(LogLevel level, std::string_view message) noexcept;
}  // namespace curf
