// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A check log for the terrain tests: each check
// prints one line with measured, expected, error and tolerance, and finish() returns the process
// exit code. Expected values never come from the plug-in; it is only measured.

#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <curf/core/status.hpp>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace terrain_test {

  inline std::string format(double value, int digits = 6) {
    std::ostringstream text;
    text << std::setprecision(digits) << value;
    return text.str();
  }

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

    // Passes when low <= measured <= high (NaN fails).
    bool within(const std::string& what, double measured, double low, double high) {
      const bool pass = measured >= low && measured <= high;
      std::ostringstream text;
      text << std::setprecision(15) << what << ": measured " << measured << " expected [" << low
           << ", " << high << "]";
      return line(text.str(), pass);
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
      return line(what + ": status " + std::to_string(static_cast<int>(status.code)) +
                      " expected " + std::to_string(static_cast<int>(expected)) +
                      message_of(status),
                  status.code == expected);
    }

    // Passes for any status other than ok.
    bool status_refused(const std::string& what, const curf::Status& status) {
      return line(what + ": status " + std::to_string(static_cast<int>(status.code)) +
                      " expected a refusal" + message_of(status),
                  status.code != curf::StatusCode::ok);
    }

    void note(const std::string& text) const { std::cout << name_ << ": " << text << '\n'; }

    bool failed() const { return failed_; }

    int finish() const {
      std::cout << name_ << (failed_ ? ": FAILED" : ": passed") << '\n';
      return failed_ ? 1 : 0;
    }

   private:
    static std::string message_of(const curf::Status& status) {
      return status.message != nullptr ? std::string(" (") + status.message + ")" : "";
    }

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

  // A status check that prints only on failure.
  inline bool quiet_status_ok(CheckLog& log, const std::string& what, const curf::Status& status) {
    if (status.code == curf::StatusCode::ok) {
      return true;
    }
    log.status_ok(what, status);
    return false;
  }

  // Bit-for-bit comparison of two arrays of trivially copyable values; prints the count of
  // differing elements and the first one.
  template <typename Value>
  bool same_bits(CheckLog& log,
                 const std::string& what,
                 const std::vector<Value>& measured,
                 const std::vector<Value>& expected) {
    if (measured.size() != expected.size()) {
      return log.is_true(
          what + ": bitwise equal",
          false,
          "sizes " + std::to_string(measured.size()) + " and " + std::to_string(expected.size()));
    }
    std::size_t differing = 0;
    std::size_t first = 0;
    for (std::size_t index = 0; index < measured.size(); ++index) {
      if (std::memcmp(&measured[index], &expected[index], sizeof(Value)) != 0) {
        first = differing == 0 ? index : first;
        ++differing;
      }
    }
    return log.is_true(what + ": bitwise equal",
                       differing == 0,
                       std::to_string(measured.size()) + " values, " + std::to_string(differing) +
                           " differ" +
                           (differing > 0 ? " (first at " + std::to_string(first) + ")" : ""));
  }

}  // namespace terrain_test
