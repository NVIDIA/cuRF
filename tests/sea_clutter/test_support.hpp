// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A check log for the sea-clutter tests: each check prints one line with measured, expected,
// error and tolerance, and finish() returns the process exit code.

#pragma once

#include <cmath>
#include <cstdint>
#include <curf/core/status.hpp>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>

namespace sea_clutter_test {

  class CheckLog {
   public:
    explicit CheckLog(std::string name) : name_(std::move(name)) {}

    bool near_abs(const std::string& what, double measured, double expected, double tolerance) {
      const double error = std::abs(measured - expected);
      return record(what, measured, expected, error, tolerance, error <= tolerance);
    }

    bool near_rel(const std::string& what, double measured, double expected, double tolerance) {
      const double error = std::abs(measured - expected) / std::abs(expected);
      return record(what, measured, expected, error, tolerance, error <= tolerance);
    }

    // Passes when measured <= limit (NaN fails).
    bool at_most(const std::string& what, double measured, double limit) {
      return record(what, measured, limit, measured, limit, measured <= limit);
    }

    // Passes when measured >= limit (NaN fails).
    bool at_least(const std::string& what, double measured, double limit) {
      return record(what, measured, limit, measured, limit, measured >= limit);
    }

    bool equal(const std::string& what, std::int64_t measured, std::int64_t expected) {
      return line(
          what + ": measured " + std::to_string(measured) + " expected " + std::to_string(expected),
          measured == expected);
    }

    bool is_true(const std::string& what, bool condition, const std::string& detail = "") {
      return line(what + (detail.empty() ? "" : ": " + detail), condition);
    }

    bool status_ok(const std::string& what, const curf::Status& status) {
      return status_code(what, status, curf::StatusCode::ok);
    }

    bool status_code(const std::string& what,
                     const curf::Status& status,
                     curf::StatusCode expected) {
      const std::string message =
          status.message != nullptr ? std::string(" (") + status.message + ")" : "";
      return line(what + ": status " + std::to_string(static_cast<int>(status.code)) +
                      " expected " + std::to_string(static_cast<int>(expected)) + message,
                  status.code == expected);
    }

    void note(const std::string& text) const { std::cout << name_ << ": " << text << '\n'; }

    int finish() const {
      std::cout << name_ << (failed_ ? ": FAILED" : ": passed") << '\n';
      return failed_ ? 1 : 0;
    }

   private:
    bool record(const std::string& what,
                double measured,
                double expected,
                double error,
                double tolerance,
                bool pass) {
      std::ostringstream text;
      text << std::setprecision(15) << what << ": measured " << measured << " expected " << expected
           << " error " << error << " tolerance " << tolerance;
      return line(text.str(), pass);
    }

    bool line(const std::string& text, bool pass) {
      std::cout << name_ << ": " << text << (pass ? " ok" : " FAIL") << '\n';
      failed_ = failed_ || !pass;
      return pass;
    }

    std::string name_;
    bool failed_ = false;
  };

}  // namespace sea_clutter_test
