// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief SDK logging (spdlog to stderr).
 */
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <cstdio>
#include <curf/core/diagnostics.hpp>

namespace curf {
  namespace {
    spdlog::level::level_enum native_level(LogLevel level) noexcept {
      switch (level) {
        case LogLevel::trace:
          return spdlog::level::trace;
        case LogLevel::debug:
          return spdlog::level::debug;
        case LogLevel::info:
          return spdlog::level::info;
        case LogLevel::warning:
          return spdlog::level::warn;
        case LogLevel::error:
          return spdlog::level::err;
        case LogLevel::off:
          return spdlog::level::off;
      }
      return spdlog::level::err;
    }

    // Diagnostics go to stderr so they never mix with a tool's stdout data.
    spdlog::logger& logger() {
      static spdlog::logger value("curf", std::make_shared<spdlog::sinks::stderr_color_sink_mt>());
      return value;
    }
  }  // namespace

  Status check_work_limits(const WorkLimits& limits,
                           std::int64_t carriers,
                           std::int64_t paths,
                           std::int64_t bytes) noexcept {
    if (limits.max_carriers < 0 || limits.max_paths < 0 || limits.max_bytes < 0 || carriers < 0 ||
        paths < 0 || bytes < 0)
      return failure(StatusCode::invalid_argument, "work limits and counts must be nonnegative");
    if (carriers <= limits.max_carriers && paths <= limits.max_paths && bytes <= limits.max_bytes)
      return success();
    // The amounts go to the log (a Status holds static text only); the
    // returned message names the first limit exceeded and the key that sets it.
    char detail[256];
    std::snprintf(detail,
                  sizeof(detail),
                  "work exceeds the configured limits: needs %lld carriers, %lld paths and %lld "
                  "bytes; limits max_carriers %lld, max_paths %lld, max_bytes %lld",
                  static_cast<long long>(carriers),
                  static_cast<long long>(paths),
                  static_cast<long long>(bytes),
                  static_cast<long long>(limits.max_carriers),
                  static_cast<long long>(limits.max_paths),
                  static_cast<long long>(limits.max_bytes));
    log(LogLevel::error, detail);
    if (carriers > limits.max_carriers)
      return failure(StatusCode::work_limit,
                     "work exceeds the configured limits: carriers above max_carriers "
                     "(execution.work_limits.max_carriers)");
    if (paths > limits.max_paths)
      return failure(StatusCode::work_limit,
                     "work exceeds the configured limits: paths above max_paths "
                     "(execution.work_limits.max_paths)");
    return failure(StatusCode::work_limit,
                   "work exceeds the configured limits: bytes above max_bytes "
                   "(execution.work_limits.max_bytes)");
  }

  void set_log_level(LogLevel level) noexcept {
    try {
      logger().set_level(native_level(level));
    } catch (...) {
      std::fputs("cuRF: logging configuration failed\n", stderr);
    }
  }

  void log(LogLevel level, std::string_view message) noexcept {
    if (level == LogLevel::off) return;
    try {
      logger().log(native_level(level), "{}", message);
    } catch (...) {
      std::fputs("cuRF: logging failed\n", stderr);
    }
  }
}  // namespace curf
