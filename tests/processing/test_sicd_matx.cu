// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>

#include <cuda/std/complex>

#include "curf/interop/matx.hpp"
#include "curf/io/sicd.hpp"

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  // MatX's host tensor export queries pointer attributes through the driver API.
  if (cudaFree(nullptr) != cudaSuccess) return 3;
  curf::io::sicd::File file(argv[1]);
  auto sample = matx::make_tensor<cuda::std::complex<float>>({1, 1}, matx::MATX_HOST_MALLOC_MEMORY);
  file.read<float>(sample, 25, 31);
  return (sample(0, 0).real() == 3.25f && sample(0, 0).imag() == -2.5f) ? 0 : 1;
}
