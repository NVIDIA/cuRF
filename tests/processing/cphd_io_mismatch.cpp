// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <sys/mman.h>
#include <unistd.h>

#include <stdexcept>

#include "curf/io/cphd.hpp"
#include "curf/io/cphd_writer.hpp"

/** @brief Interpose only the I/O bootstrap to model a mismatched optional library. */
extern "C" const char* curf_io_contract_digest(void) {
  return "0000000000000000000000000000000000000000000000000000000000000000";
}

/** @brief Require mismatch rejection before precision/record inspection or file access. */
int main() {
  DLTensor invalid{};
  try {
    curf::io::cphd::decode_signal_host<float>({},
                                              nullptr,
                                              invalid,
                                              curf::io::cphd::SampleFormat::cf8,
                                              1,
                                              1,
                                              curf::io::cphd::AmplitudeScaling::none);
  } catch (const std::runtime_error&) {
    void* protected_record = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (protected_record == MAP_FAILED) return 1;
    try {
      curf::io::cphd::Writer writer(
          "/tmp/curf-mismatch-must-not-create",
          *static_cast<const curf::io::cphd::ProductMetadata*>(protected_record));
    } catch (const std::runtime_error&) {
      munmap(protected_record, 4096);
      return 0;
    } catch (...) {
      munmap(protected_record, 4096);
      return 1;
    }
    munmap(protected_record, 4096);
    return 1;
  } catch (...) {
    return 1;
  }
  return 1;
}
