// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Check tool: run the model alone and write its scatterers as CSV. DO NOT EDIT.
 *
 * Usage: model_dump <case.yaml> <transmissions.csv> <out.csv>
 *
 * case.yaml holds one "name: value" per line: the model's parameters, seed and
 * max_scatterers, exactly as they go in a pipeline file. transmissions.csv has
 * the header epoch_gps_ns,time_s,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s. The output
 * has one row per transmission and scatterer, in the format of
 * check/reference.csv, so the skill's check.py can compare the two.
 */
#include <vector>

#include "dump_support.hpp"

int main(int argc, char** argv) {
  using namespace plugin_model;
  return dump::guarded_main(
      argc,
      argv,
      3,
      "<case.yaml> <transmissions.csv> <out.csv>",
      [](char** arguments) {
        const char* case_file = arguments[1];
        const char* transmission_file = arguments[2];
        const char* out = arguments[3];
        const dump::CaseValues values = dump::read_case_values(case_file);
        const dump::Transmissions transmissions = dump::read_transmissions(transmission_file);
        const std::size_t tx_count = transmissions.rows.size();
        std::vector<Scatterer> rows(tx_count * values.capacity);
        const State state = make_state(values.parameters);
        const Block block{transmissions.epoch_gps_ns, transmissions.rows.data(), tx_count};
        const std::size_t count = generate(values.parameters,
                                           state,
                                           values.seed,
                                           block,
                                           Output{rows.data(), values.capacity});
        dump::write_rows(out, rows, tx_count, count, values.capacity);
      });
}
