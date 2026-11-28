// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "curf/curf.hpp"

void ck(cudaError_t e) {
  if (e) {
    throw std::runtime_error(cudaGetErrorString(e));
  }
}

struct Memory {
  void* p{};

  explicit Memory(size_t n) {
    ck(cudaMalloc(&p, n));
    ck(cudaMemset(p, 0, n));
  }

  ~Memory() { cudaFree(p); }
};

// Report separate host-submission and completion costs after one cold invocation.
template <class F>
void time_it(const char* name, cudaStream_t stream, F f) {
  std::vector<double> host, total;
  for (int i = 0; i < 6; i++) {
    ck(cudaStreamSynchronize(stream));
    auto a = std::chrono::steady_clock::now();
    f();
    auto b = std::chrono::steady_clock::now();
    ck(cudaStreamSynchronize(stream));
    auto c = std::chrono::steady_clock::now();
    double h = std::chrono::duration<double, std::milli>(b - a).count(),
           t = std::chrono::duration<double, std::milli>(c - a).count();
    if (i == 0) {
      std::printf("%s first enqueue_ms=%.6f complete_ms=%.6f\n", name, h, t);
    } else {
      host.push_back(h);
      total.push_back(t);
    }
  }
  std::sort(host.begin(), host.end());
  std::sort(total.begin(), total.end());
  std::printf("%s warm enqueue_ms=%.6f complete_ms=%.6f\n", name, host[2], total[2]);
}

// Measure interchangeable formation profiles without imposing a timing acceptance threshold.
template <class T, class G>
void bp(cudaStream_t stream) {
  constexpr int p = 2048, k = 1025, side = 1024;
  Memory x(size_t(p) * k * sizeof(std::complex<T>)), g(size_t(p) * 3 * sizeof(G)),
      r(size_t(p) * 3 * sizeof(G)), o(size_t(side) * side * sizeof(std::complex<T>));
  std::vector<G> positions(p * 3);
  for (int i = 0; i < p; ++i) {
    positions[i * 3] = G(-500 + 1000.0 * i / (p - 1));
    positions[i * 3 + 1] = 10000;
    positions[i * 3 + 2] = 5000;
  }
  ck(cudaMemcpy(g.p, positions.data(), positions.size() * sizeof(G), cudaMemcpyHostToDevice));
  int ordinal;
  ck(cudaGetDevice(&ordinal));
  DLDevice d{kDLCUDA, ordinal};
  auto in = curf::make_tensor_descriptor(static_cast<std::complex<T>*>(x.p),
                                         std::array<int64_t, 2>{p, k},
                                         d);
  auto pos = curf::make_tensor_descriptor(static_cast<G*>(g.p), std::array<int64_t, 2>{p, 3}, d);
  auto ref = curf::make_tensor_descriptor(static_cast<G*>(r.p), std::array<int64_t, 2>{p, 3}, d);
  auto out = curf::make_tensor_descriptor(static_cast<std::complex<T>*>(o.p),
                                          std::array<int64_t, 2>{side, side},
                                          d);
  curf::coordinates::CoordinateFrame frame(curf::coordinates::CoordinateFrameType::scene_local,
                                           curf::coordinates::Ellipsoid::wgs84);
  curf::coordinates::ImageGrid grid(frame, {-128, -128, 0}, {0, .25, 0}, {.25, 0, 0}, side, side);
  using Backend = curf::signal::BackprojectionBackend;
  struct NamedBackend {
    Backend selector;
    const char* id;
  };
  constexpr std::array backends{
      NamedBackend{Backend::direct_fp64, "direct_fp64"},
      NamedBackend{Backend::direct_mixed, "direct_mixed"},
      NamedBackend{Backend::direct_fp64_phase_lut, "direct_fp64_phase_lut"},
      NamedBackend{Backend::direct_mixed_phase_lut, "direct_mixed_phase_lut"},
      NamedBackend{Backend::direct_fp32, "direct_fp32"},
      NamedBackend{Backend::direct_fp32_phase_lut, "direct_fp32_phase_lut"},
      NamedBackend{Backend::direct_compensated_phase_lut, "direct_compensated_phase_lut"},
      NamedBackend{Backend::block_taylor_fast, "block_taylor_fast"},
  };
  for (const auto& backend : backends) {
    char label[96];
    std::snprintf(label, sizeof label, "%s_%zu_%zu", backend.id, sizeof(T), sizeof(G));
    time_it(label, stream, [&] {
      curf::signal::backproject<T, G>(in.dl_tensor(),
                                      pos.dl_tensor(),
                                      ref.dl_tensor(),
                                      grid,
                                      out.dl_tensor(),
                                      1,
                                      -512,
                                      9.6e9,
                                      backend.selector,
                                      stream);
    });
  }
}

// Measure compression and generated-window paths with caller-owned device buffers.
template <class T>
void fft(cudaStream_t stream) {
  constexpr int p = 2048, k = 4096;
  Memory x(size_t(p) * k * sizeof(std::complex<T>)), o(size_t(p) * k * sizeof(std::complex<T>)),
      w(k * sizeof(T));
  int ordinal;
  ck(cudaGetDevice(&ordinal));
  DLDevice d{kDLCUDA, ordinal};
  auto in = curf::make_tensor_descriptor(static_cast<std::complex<T>*>(x.p),
                                         std::array<int64_t, 2>{p, k},
                                         d),
       out = curf::make_tensor_descriptor(static_cast<std::complex<T>*>(o.p),
                                          std::array<int64_t, 2>{p, k},
                                          d);
  auto win = curf::make_tensor_descriptor(static_cast<T*>(w.p), std::array<int64_t, 1>{k}, d);
  char label[64];
  std::snprintf(label, sizeof label, "compression_%zu", sizeof(T));
  time_it(label, stream, [&] {
    curf::signal::sar_range_compress<T>(in.dl_tensor(), out.dl_tensor(), stream);
  });
  std::snprintf(label, sizeof label, "window_%zu", sizeof(T));
  curf::signal::WindowSpec spec(curf::signal::WindowType::hann);
  time_it(label, stream, [&] { curf::signal::generate_window<T>(win.dl_tensor(), spec, stream); });
}

int main() {
  try {
    cudaStream_t s;
    ck(cudaStreamCreate(&s));
    bp<float, float>(s);
    bp<float, double>(s);
    bp<double, double>(s);
    fft<float>(s);
    fft<double>(s);
    ck(cudaStreamDestroy(s));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
