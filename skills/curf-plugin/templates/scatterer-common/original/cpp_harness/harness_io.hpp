// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief File handling of a C++ harness for a scatterer model. Leave it as it is.
 *
 * harness.cpp calls harness::run() with one function that returns the
 * original code's scatterers for one transmission. run() reads the case and
 * the transmissions, calls that function once per transmission, and writes
 * the result. With no arguments it reads check/case.yaml and
 * check/transmissions.csv and writes check/reference.csv; with three,
 * <case.yaml> <transmissions.csv> <out.csv>, it uses those (check.py does
 * this). It must be started from the project directory, which run.sh does.
 */
#pragma once

#include <complex>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace harness {
  inline std::string trim(const std::string& text) {
    const auto first = text.find_first_not_of(" \t\r\n\"'");
    if (first == std::string::npos) return {};
    const auto last = text.find_last_not_of(" \t\r\n\"'");
    return text.substr(first, last - first + 1);
  }

  /** The "name: value" lines of a case file. */
  class Values {
   public:
    explicit Values(const std::string& path) : path_(path) {
      std::ifstream file(path);
      if (!file) throw std::runtime_error("cannot read " + path);
      std::string line;
      while (std::getline(file, line)) {
        const auto colon = line.find(':');
        if (trim(line).empty() || trim(line)[0] == '#' || colon == std::string::npos) continue;
        values_[trim(line.substr(0, colon))] = trim(line.substr(colon + 1));
      }
    }
    /** The value of `name` as text; fails if the file has no such name. */
    const std::string& text(const std::string& name) const {
      const auto found = values_.find(name);
      if (found == values_.end()) throw std::runtime_error(path_ + " has no value for " + name);
      return found->second;
    }
    double real(const std::string& name) const { return std::stod(text(name)); }
    long long integer(const std::string& name) const { return std::stoll(text(name)); }

   private:
    std::string path_;
    std::map<std::string, std::string> values_;
  };

  /** One transmission of the block. */
  struct Transmission {
    long long epoch_gps_ns;  ///< block reference time, GPS nanoseconds
    double time_s;           ///< emission time, seconds after the epoch
    double position_m[3];    ///< transmit antenna position, scene frame
    double velocity_m_s[3];  ///< transmit antenna velocity, scene frame
  };

  /** One scatterer as one transmission sees it. */
  struct Scatterer {
    double position_m[3];            ///< scene frame, meters
    double velocity_m_s[3];          ///< scene frame, meters per second
    std::complex<double> amplitude;  ///< sqrt(m^2): the square root of the RCS, with the phase
  };

  /**
   * Read the case and the transmissions, call
   *   std::vector<Scatterer> scatterers(const Values& parameters, const Transmission&)
   * once per transmission, and write what it returns. Every transmission must
   * return the same number of scatterers, in the same order.
   */
  template <class ScatterersOf>
  int run(int argc, char** argv, ScatterersOf&& scatterers) {
    try {
      if (argc != 1 && argc != 4)
        throw std::runtime_error("usage: harness [<case.yaml> <transmissions.csv> <out.csv>]");
      const std::string case_file = argc == 4 ? argv[1] : "check/case.yaml";
      const std::string transmission_file = argc == 4 ? argv[2] : "check/transmissions.csv";
      const std::string output = argc == 4 ? argv[3] : "check/reference.csv";
      const Values parameters(case_file);

      std::ifstream file(transmission_file);
      if (!file) throw std::runtime_error("cannot read " + transmission_file);
      std::vector<Transmission> transmissions;
      std::string line;
      std::getline(file, line);  // header
      while (std::getline(file, line)) {
        if (trim(line).empty()) continue;
        std::stringstream cells(line);
        std::string cell;
        std::vector<std::string> row;
        while (std::getline(cells, cell, ',')) row.push_back(trim(cell));
        if (row.size() != 8) throw std::runtime_error("transmission row needs 8 columns: " + line);
        Transmission transmission{};
        transmission.epoch_gps_ns = std::stoll(row[0]);
        transmission.time_s = std::stod(row[1]);
        for (int axis = 0; axis < 3; ++axis) {
          transmission.position_m[axis] = std::stod(row[2 + axis]);
          transmission.velocity_m_s[axis] = std::stod(row[5 + axis]);
        }
        transmissions.push_back(transmission);
      }

      std::FILE* out = std::fopen(output.c_str(), "w");
      if (!out) throw std::runtime_error("cannot write " + output);
      std::fprintf(out,
                   "transmission,scatterer,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s,"
                   "amplitude_re,amplitude_im\n");
      std::size_t count = 0;
      for (std::size_t t = 0; t < transmissions.size(); ++t) {
        const std::vector<Scatterer> rows = scatterers(parameters, transmissions[t]);
        if (t > 0 && rows.size() != count)
          throw std::runtime_error("every transmission must have the same number of scatterers");
        count = rows.size();
        for (std::size_t i = 0; i < rows.size(); ++i)
          std::fprintf(out,
                       "%zu,%zu,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                       t,
                       i,
                       rows[i].position_m[0],
                       rows[i].position_m[1],
                       rows[i].position_m[2],
                       rows[i].velocity_m_s[0],
                       rows[i].velocity_m_s[1],
                       rows[i].velocity_m_s[2],
                       rows[i].amplitude.real(),
                       rows[i].amplitude.imag());
      }
      std::fclose(out);
      std::printf("wrote %s: %zu transmissions, %zu scatterers each\n",
                  output.c_str(),
                  transmissions.size(),
                  count);
      return 0;
    } catch (const std::exception& error) {
      std::fprintf(stderr, "harness: %s\n", error.what());
      return 1;
    }
  }
}  // namespace harness
