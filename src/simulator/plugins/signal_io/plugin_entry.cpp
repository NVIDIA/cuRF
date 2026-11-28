// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Plugin entry points for the signal and detection writers, which PD and FMCW share.
 */
#include "curf_plugin_build.hpp"

namespace curf::io {
  Status register_signal_writer(Registry&) noexcept;
  Status register_detection_writer(Registry&) noexcept;

  namespace {
    // A failed second registration does not undo the first.
    Status register_writers(Registry& registry) noexcept {
      const Status status = register_signal_writer(registry);
      return is_ok(status) ? register_detection_writer(registry) : status;
    }
  }  // namespace
}  // namespace curf::io

CURF_DEFINE_PLUGIN(curf::io::register_writers)
