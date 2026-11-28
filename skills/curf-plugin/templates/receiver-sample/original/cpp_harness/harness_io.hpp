// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief File handling of a C++ harness for a receiver effect. Leave it as it is.
 *
 * harness.cpp calls harness::run() with one function that applies the
 * original code to the samples. run() reads check/case.yaml and the sample
 * file, calls that function, and writes the result. With no arguments it
 * reads check/input.c64 and check/input.txt and writes check/reference.c64;
 * with three, <input.c64> <input.txt> <out.c64>, it uses those (check.py does
 * this). It must be started from the project directory, which run.sh does.
 */
#pragma once

#include <complex>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <map>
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

  /** The "name: value" lines of a file. */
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

  /** Where the samples of a file sit. */
  struct Layout {
    long long n_ch, n_pulse, n_samp;
    long long first_pulse;  ///< index of the file's first pulse
    double axis0_s;         ///< time of sample 0 after the window's reference time
    double sample_rate_hz;
  };

  /** Complex float samples in sqrt(W), ordered channel, then pulse, then sample. */
  using Samples = std::vector<std::complex<float>>;

  /**
   * Read the case and the samples, call
   *   apply(const Values& parameters, const Layout& layout, Samples& samples)
   * which replaces each sample by the original code's output, and write them.
   */
  template <class Apply>
  int run(int argc, char** argv, Apply&& apply) {
    try {
      if (argc != 1 && argc != 4)
        throw std::runtime_error("usage: harness [<input.c64> <input.txt> <out.c64>]");
      const std::string input = argc == 4 ? argv[1] : "check/input.c64";
      const std::string layout_file = argc == 4 ? argv[2] : "check/input.txt";
      const std::string output = argc == 4 ? argv[3] : "check/reference.c64";
      const Values parameters("check/case.yaml");
      const Values text(layout_file);
      const Layout layout{text.integer("n_ch"),
                          text.integer("n_pulse"),
                          text.integer("n_samp"),
                          text.integer("first_pulse"),
                          text.real("axis0_s"),
                          text.real("sample_rate_hz")};
      const std::size_t count =
          static_cast<std::size_t>(layout.n_ch * layout.n_pulse * layout.n_samp);
      Samples samples(count);
      std::FILE* in = std::fopen(input.c_str(), "rb");
      if (!in) throw std::runtime_error("cannot read " + input);
      const std::size_t got = std::fread(samples.data(), sizeof(samples[0]), count, in);
      std::fclose(in);
      if (got != count) throw std::runtime_error(input + " does not match " + layout_file);
      apply(parameters, layout, samples);
      if (samples.size() != count)
        throw std::runtime_error("the number of samples must not change");
      std::FILE* out = std::fopen(output.c_str(), "wb");
      if (!out) throw std::runtime_error("cannot write " + output);
      std::fwrite(samples.data(), sizeof(samples[0]), count, out);
      std::fclose(out);
      std::printf("wrote %s: %lld channels, %lld pulses, %lld samples\n",
                  output.c_str(),
                  layout.n_ch,
                  layout.n_pulse,
                  layout.n_samp);
      return 0;
    } catch (const std::exception& error) {
      std::fprintf(stderr, "harness: %s\n", error.what());
      return 1;
    }
  }
}  // namespace harness
