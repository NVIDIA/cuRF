// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Check tool: run the model's kernels alone and write its scatterers as CSV.
 * DO NOT EDIT.
 *
 * Usage: model_dump <case.yaml> <transmissions.csv> <out.csv>
 *
 * The file formats are those of the host track's tool; see dump_support.hpp.
 */
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "dump_support.hpp"

namespace {
  void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess)
      throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
  }
}  // namespace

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
        const std::size_t cells = tx_count * values.capacity;
        if (cells == 0) throw std::runtime_error("no transmissions");

        cudaStream_t stream = nullptr;
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        Transmission* device_transmissions = nullptr;
        Scatterer* device_rows = nullptr;
        check(cudaMalloc(&device_transmissions, tx_count * sizeof(Transmission)), "cudaMalloc");
        check(cudaMalloc(&device_rows, cells * sizeof(Scatterer)), "cudaMalloc");
        // All-ones bytes are NaN, so a row the model leaves unwritten is caught.
        check(cudaMemset(device_rows, 0xff, cells * sizeof(Scatterer)), "cudaMemset");
        check(cudaMemcpy(device_transmissions,
                         transmissions.rows.data(),
                         tx_count * sizeof(Transmission),
                         cudaMemcpyHostToDevice),
              "cudaMemcpy");

        State state = make_state(values.parameters);
        const Block block{transmissions.epoch_gps_ns, transmissions.rows.data(), tx_count};
        const std::size_t count = generate(values.parameters,
                                           state,
                                           values.seed,
                                           block,
                                           device_transmissions,
                                           Output{device_rows, values.capacity},
                                           stream);
        check(cudaStreamSynchronize(stream), "the model's kernels");
        check(cudaGetLastError(), "the model's kernels");
        std::vector<Scatterer> rows(cells);
        check(
            cudaMemcpy(rows.data(), device_rows, cells * sizeof(Scatterer), cudaMemcpyDeviceToHost),
            "cudaMemcpy");
        destroy_state(state);
        cudaFree(device_rows);
        cudaFree(device_transmissions);
        cudaStreamDestroy(stream);
        dump::write_rows(out, rows, tx_count, count, values.capacity);
      });
}
