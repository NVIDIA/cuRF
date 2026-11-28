// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Reading a check case ("name: value" lines) into Parameters, for model_dump.
 * DO NOT EDIT.
 */
#pragma once

#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>

#include "model.hpp"

namespace plugin_model::dump {
  inline std::string trim(const std::string& text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
  }

  inline std::string unquote(const std::string& text) {
    if (text.size() >= 2 && (text.front() == '"' || text.front() == '\'') &&
        text.back() == text.front())
      return text.substr(1, text.size() - 2);
    return text;
  }

  // "name: value" lines; '#' starts a comment line.
  inline std::map<std::string, std::string> read_case(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot read " + path);
    std::map<std::string, std::string> values;
    std::string line;
    while (std::getline(file, line)) {
      line = trim(line);
      if (line.empty() || line[0] == '#') continue;
      const auto colon = line.find(':');
      if (colon == std::string::npos)
        throw std::runtime_error("case line is not 'name: value': " + line);
      values[trim(line.substr(0, colon))] = unquote(trim(line.substr(colon + 1)));
    }
    return values;
  }

  inline double parse_real(const std::string& name, const std::string& text) {
    std::size_t used = 0;
    const double value = std::stod(text, &used);
    if (used != text.size()) throw std::runtime_error(name + " is not a number: " + text);
    return value;
  }

  inline std::int64_t parse_integer(const std::string& name, const std::string& text) {
    std::size_t used = 0;
    const long long value = std::stoll(text, &used);
    if (used != text.size()) throw std::runtime_error(name + " is not an integer: " + text);
    return value;
  }

  using Case = std::map<std::string, std::string>;

  inline double take_real(Case& values,
                          const char* name,
                          double fallback,
                          double low,
                          double high) {
    const auto found = values.find(name);
    if (found == values.end()) return fallback;
    const double value = parse_real(name, found->second);
    values.erase(found);
    if (!(value >= low && value <= high))
      throw std::runtime_error(std::string(name) + " is outside its declared bounds");
    return value;
  }

  inline std::int64_t take_integer(Case& values,
                                   const char* name,
                                   std::int64_t fallback,
                                   std::int64_t low,
                                   std::int64_t high) {
    const auto found = values.find(name);
    if (found == values.end()) return fallback;
    const std::int64_t value = parse_integer(name, found->second);
    values.erase(found);
    if (value < low || value > high)
      throw std::runtime_error(std::string(name) + " is outside its declared bounds");
    return value;
  }

  inline std::string take_text(Case& values, const char* name, const char*, int, int) {
    const auto found = values.find(name);
    if (found == values.end())
      throw std::runtime_error(std::string("case has no value for ") + name);
    std::string value = found->second;
    values.erase(found);
    return value;
  }

#define MODEL_DUMP_READ(kind, name, dimension, description, fallback, minimum, maximum) \
  parameters.name = take_##kind(values, #name, fallback, minimum, maximum);

  /** The model's parameters from a case; each one read is removed from `values`. */
  inline Parameters take_parameters(Case& values) {
    Parameters parameters{};
#define PARAM MODEL_DUMP_READ
#include "parameters.def"
#undef PARAM
    return parameters;
  }

  /**
   * Run `body(argv)` when the tool got `arguments` arguments, printing an
   * exception as an error; returns the tool's exit code.
   */
  template <class Body>
  int guarded_main(int argc, char** argv, int arguments, const char* usage, Body&& body) {
    if (argc != arguments + 1) {
      std::fprintf(stderr, "usage: model_dump %s\n", usage);
      return 2;
    }
    try {
      body(argv);
      return 0;
    } catch (const std::exception& error) {
      std::fprintf(stderr, "model_dump: %s\n", error.what());
      return 1;
    }
  }
}  // namespace plugin_model::dump
