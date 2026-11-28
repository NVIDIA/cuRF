// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <curf/signal/window.hpp>

int main() {
  const curf::signal::WindowSpec spec;
  return spec.c_record().type == CURF_WINDOW_NONE ? 0 : 1;
}
