// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Reading the check case and writing scatterer rows, for model_dump. DO NOT EDIT.
 */
#pragma once

#include <sstream>
#include <vector>

#include "case_reader.hpp"

namespace plugin_model::dump {
  inline std::vector<std::string> split(const std::string& line) {
    std::vector<std::string> cells;
    std::stringstream stream(line);
    std::string cell;
    while (std::getline(stream, cell, ',')) cells.push_back(trim(cell));
    return cells;
  }

  struct Transmissions {
    std::int64_t epoch_gps_ns = 0;
    std::vector<Transmission> rows;
  };

  inline Transmissions read_transmissions(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot read " + path);
    Transmissions result;
    std::string line;
    std::getline(file, line);  // header
    while (std::getline(file, line)) {
      if (trim(line).empty()) continue;
      const std::vector<std::string> cells = split(line);
      if (cells.size() != 8) throw std::runtime_error("transmission row needs 8 columns: " + line);
      result.epoch_gps_ns = parse_integer("epoch_gps_ns", cells[0]);
      Transmission row{};
      row.time_s = parse_real("time_s", cells[1]);
      for (int axis = 0; axis < 3; ++axis) {
        row.position_m[axis] = parse_real("position", cells[2 + axis]);
        row.velocity_m_s[axis] = parse_real("velocity", cells[5 + axis]);
      }
      result.rows.push_back(row);
    }
    return result;
  }

  /** The parameters, seed and capacity of a case file. */
  struct CaseValues {
    Parameters parameters;
    std::uint64_t seed;
    std::size_t capacity;
  };

  inline CaseValues read_case_values(const std::string& path) {
    Case values = read_case(path);
    CaseValues result{};
    result.parameters = take_parameters(values);
    result.seed = static_cast<std::uint64_t>(take_integer(values, "seed", 0, 0, INT64_MAX));
    if (!values.count("max_scatterers")) throw std::runtime_error("case has no max_scatterers");
    result.capacity =
        static_cast<std::size_t>(take_integer(values, "max_scatterers", 0, 1, INT32_MAX));
    if (!values.empty())
      throw std::runtime_error("case names a parameter the model does not declare: " +
                               values.begin()->first);
    return result;
  }

  /** Write rows[t * capacity + i] for count scatterers per transmission. */
  inline void write_rows(const std::string& path,
                         const std::vector<Scatterer>& rows,
                         std::size_t tx_count,
                         std::size_t count,
                         std::size_t capacity) {
    if (count > capacity)
      throw std::runtime_error("the model produced " + std::to_string(count) +
                               " scatterers per transmission but max_scatterers is " +
                               std::to_string(capacity));
    std::FILE* out = std::fopen(path.c_str(), "w");
    if (!out) throw std::runtime_error("cannot write " + path);
    std::fprintf(out,
                 "transmission,scatterer,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s,"
                 "amplitude_re,amplitude_im\n");
    for (std::size_t t = 0; t < tx_count; ++t)
      for (std::size_t i = 0; i < count; ++i) {
        const Scatterer& row = rows[t * capacity + i];
        std::fprintf(out,
                     "%zu,%zu,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                     t,
                     i,
                     row.position_m[0],
                     row.position_m[1],
                     row.position_m[2],
                     row.velocity_m_s[0],
                     row.velocity_m_s[1],
                     row.velocity_m_s[2],
                     row.amplitude[0],
                     row.amplitude[1]);
      }
    std::fclose(out);
  }
}  // namespace plugin_model::dump
