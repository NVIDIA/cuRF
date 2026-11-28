// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Check tool: apply the effect to a sample file on the host. DO NOT EDIT.
 *
 * Usage: model_dump <case.yaml> <input.c64> <input.txt> <out.c64>
 *
 * case.yaml holds one "name: value" per line: the effect's parameters and
 * seed, exactly as they go in a pipeline file. input.c64 holds complex
 * samples as little-endian float32 pairs (re, im), ordered channel, then
 * pulse, then sample; input.txt holds "name: value" lines n_ch, n_pulse,
 * n_samp, first_pulse, axis0_s and sample_rate_hz. The output has the layout
 * of the input.
 */
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "case_reader.hpp"

namespace {
  using namespace plugin_model;
  using namespace plugin_model::dump;

  std::vector<Sample> read_samples(const std::string& path, std::size_t count) {
    std::FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) throw std::runtime_error("cannot read " + path);
    std::vector<Sample> samples(count);
    const std::size_t got = std::fread(samples.data(), sizeof(Sample), count, file);
    const bool more = std::fgetc(file) != EOF;
    std::fclose(file);
    if (got != count || more)
      throw std::runtime_error(path + " does not hold n_ch * n_pulse * n_samp samples");
    return samples;
  }
}  // namespace

int main(int argc, char** argv) {
  return dump::guarded_main(
      argc,
      argv,
      4,
      "<case.yaml> <input.c64> <input.txt> <out.c64>",
      [](char** arguments) {
        dump::Case values = dump::read_case(arguments[1]);
        const Parameters parameters = take_parameters(values);
        const std::uint64_t seed =
            static_cast<std::uint64_t>(dump::take_integer(values, "seed", 0, 0, INT64_MAX));
        if (!values.empty())
          throw std::runtime_error("case names a parameter the model does not declare: " +
                                   values.begin()->first);

        dump::Case layout = dump::read_case(arguments[3]);
        const auto need = [&layout](const char* name) {
          if (!layout.count(name))
            throw std::runtime_error(std::string("input.txt has no ") + name);
          return layout[name];
        };
        const std::int64_t channels = dump::parse_integer("n_ch", need("n_ch"));
        const std::int64_t pulses = dump::parse_integer("n_pulse", need("n_pulse"));
        const std::int64_t count = dump::parse_integer("n_samp", need("n_samp"));
        const std::int64_t first_pulse = dump::parse_integer("first_pulse", need("first_pulse"));
        const double axis0_s = dump::parse_real("axis0_s", need("axis0_s"));
        const double rate_hz = dump::parse_real("sample_rate_hz", need("sample_rate_hz"));
        if (channels < 1 || pulses < 1 || count < 1 || !(rate_hz > 0))
          throw std::runtime_error("input.txt describes no samples");

        const std::size_t total = static_cast<std::size_t>(channels * pulses * count);
        std::vector<Sample> samples = read_samples(arguments[2], total);
        const Constants constants = make_constants(parameters);
        std::size_t index = 0;
        for (std::int64_t channel = 0; channel < channels; ++channel)
          for (std::int64_t pulse = 0; pulse < pulses; ++pulse)
            for (std::int64_t sample = 0; sample < count; ++sample, ++index) {
              const SampleContext at{static_cast<std::int32_t>(channel),
                                     first_pulse + pulse,
                                     static_cast<std::int32_t>(sample),
                                     axis0_s + static_cast<double>(sample) * (1.0 / rate_hz),
                                     seed};
              samples[index] = apply_sample(constants, samples[index], at);
            }

        std::FILE* out = std::fopen(arguments[4], "wb");
        if (!out) throw std::runtime_error(std::string("cannot write ") + arguments[4]);
        std::fwrite(samples.data(), sizeof(Sample), total, out);
        std::fclose(out);
      });
}
