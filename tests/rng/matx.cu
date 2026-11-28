// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cmath>
#include <curf/core/matx.hpp>
#include <curf/core/rng_matx.hpp>
#include <limits>
#include <vector>

#include "support.hpp"

namespace {
  using namespace curf;
  using namespace curf::rng;
  Tensor allocate(MemoryPool& pool, const Stream& stream, DType dtype, std::size_t count) {
    Tensor value;
    test::ok(Tensor::allocate(pool,
                              dtype,
                              std::array<std::int64_t, 1>{static_cast<std::int64_t>(count)},
                              stream,
                              value));
    test::ok(value.record_use(stream));
    return value;
  }
  void host_setup() {
    std::array<Sample, 3> samples{rng_test::sample(0), rng_test::sample(1), rng_test::sample(2)};
    Generator<Distribution::raw> raw_generator;
    Generator<Distribution::normal> normal_generator;
    test::ok(make_generator(samples.data(), samples.size(), raw_generator));
    test::ok(make_generator(samples.data(), samples.size(), normal_generator));
    test::require(
        raw_generator.Rank() == 1 && raw_generator.Size(0) == 3 && raw_generator.Size(1) == 0,
        "MatX generator shape is wrong");
    std::uint32_t expected = 0;
    test::require(raw(samples[1].key, samples[1].index, expected) && raw_generator(1) == expected,
                  "MatX host access lost a semantic identity");
    test::require(
        raw_generator(-1) == 0 && raw_generator(3) == 0 && std::isnan(normal_generator(-1)),
        "MatX generator invalid access is unsafe");
    const auto preserved = raw_generator(1);
    test::require(
        make_generator<Distribution::raw>(nullptr, 1, raw_generator).code ==
                StatusCode::invalid_argument &&
            make_generator(samples.data(), 0, raw_generator).code == StatusCode::invalid_argument &&
            make_generator(samples.data(),
                           static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) + 1,
                           raw_generator)
                    .code == StatusCode::work_limit &&
            raw_generator.Size(0) == 3 && raw_generator(1) == preserved,
        "MatX setup accepted overflow or changed an existing generator");
    MemoryPool pool;
    test::ok(MemoryPool::create({Device::host, -1, 4096}, pool));
    Tensor output;
    test::ok(Tensor::allocate(pool, DType::u32, std::array<std::int64_t, 1>{3}, output));
    MatXView<std::uint32_t, 1> view;
    test::ok(output.matx(view));
    (view.tensor() = raw_generator).run(matx::SingleThreadedHostExecutor{});
    for (int i = 0; i < 3; ++i)
      test::require(static_cast<std::uint32_t*>(output.data())[i] == raw_generator(i),
                    "MatX host executor changed a semantic draw");
  }
  void gpu_expression() {
    constexpr std::size_t count = 257;
    Stream stream;
    test::ok(Stream::create(0, stream));
    MemoryPool pool;
    test::ok(MemoryPool::create({Device::cuda, 0, 2 * 1024 * 1024}, pool));
    std::vector<Sample> samples(count);
    for (std::size_t i = 0; i < count; ++i) samples[i] = rng_test::sample(i);
    samples[count - 1].index.transmission_id = -1;
    auto sample_owner = allocate(pool, stream, DType::u8, count * sizeof(Sample));
    auto raw_owner = allocate(pool, stream, DType::u32, count);
    auto chunk_owner = allocate(pool, stream, DType::u32, count);
    auto uniform_owner = allocate(pool, stream, DType::f32, count);
    auto normal_owner = allocate(pool, stream, DType::f32, count);
    auto* device_samples = static_cast<Sample*>(sample_owner.data());
    test::cuda_ok(cudaMemcpyAsync(device_samples,
                                  samples.data(),
                                  count * sizeof(Sample),
                                  cudaMemcpyHostToDevice,
                                  stream.handle()));
    MatXView<std::uint32_t, 1> raw_view;
    MatXView<float, 1> uniform_view;
    MatXView<float, 1> normal_view;
    test::ok(raw_owner.matx(raw_view));
    test::ok(uniform_owner.matx(uniform_view));
    test::ok(normal_owner.matx(normal_view));
    Generator<Distribution::raw> raw_generator;
    Generator<Distribution::uniform> uniform_generator;
    Generator<Distribution::normal> normal_generator;
    test::ok(make_generator(device_samples, count, raw_generator));
    test::ok(make_generator(device_samples, count, uniform_generator));
    test::ok(make_generator(device_samples, count, normal_generator));
    (raw_view.tensor() = raw_generator).run(matx::cudaExecutor{stream.handle()});
    (uniform_view.tensor() = 2.0f * uniform_generator + 3.0f)
        .run(matx::cudaExecutor{stream.handle()});
    (normal_view.tensor() = normal_generator).run(matx::cudaExecutor{stream.handle()});
    test::cuda_ok(cudaGetLastError());
    // The chunk index restarts at zero, but every Sample keeps its identity.
    constexpr std::size_t chunk = 31;
    for (std::size_t start = 0; start < count; start += chunk) {
      const auto length = std::min(chunk, count - start);
      Tensor part;
      test::ok(chunk_owner.view(std::array<std::int64_t, 1>{static_cast<std::int64_t>(length)},
                                std::array<std::int64_t, 1>{1},
                                start * sizeof(std::uint32_t),
                                part));
      MatXView<std::uint32_t, 1> part_view;
      test::ok(part.matx(part_view));
      Generator<Distribution::raw> part_generator;
      test::ok(make_generator(device_samples + start, length, part_generator));
      (part_view.tensor() = part_generator).run(matx::cudaExecutor{stream.handle()});
      test::cuda_ok(cudaGetLastError());
    }
    std::vector<std::uint32_t> raw_host(count);
    std::vector<std::uint32_t> chunk_host(count);
    std::vector<float> uniform_host(count);
    std::vector<float> normal_host(count);
    test::cuda_ok(cudaMemcpyAsync(raw_host.data(),
                                  raw_owner.data(),
                                  count * sizeof(std::uint32_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.handle()));
    test::cuda_ok(cudaMemcpyAsync(chunk_host.data(),
                                  chunk_owner.data(),
                                  count * sizeof(std::uint32_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.handle()));
    test::cuda_ok(cudaMemcpyAsync(uniform_host.data(),
                                  uniform_owner.data(),
                                  count * sizeof(float),
                                  cudaMemcpyDeviceToHost,
                                  stream.handle()));
    test::cuda_ok(cudaMemcpyAsync(normal_host.data(),
                                  normal_owner.data(),
                                  count * sizeof(float),
                                  cudaMemcpyDeviceToHost,
                                  stream.handle()));
    test::ok(stream.synchronize());
    for (std::size_t i = 0; i < count; ++i) {
      test::require(raw_host[i] == chunk_host[i], "MatX launch split changed the raw realization");
      if (i == count - 1) {
        test::require(raw_host[i] == 0 && std::isnan(uniform_host[i]) && std::isnan(normal_host[i]),
                      "MatX invalid identity did not produce the documented sentinel");
        continue;
      }
      std::uint32_t word = 0;
      float u = 0;
      float n = 0;
      test::require(raw(samples[i].key, samples[i].index, word) &&
                        uniform(samples[i].key, samples[i].index, u) &&
                        normal(samples[i].key, samples[i].index, n),
                    "MatX scalar reference failed");
      test::require(raw_host[i] == word && uniform_host[i] == 2.0f * u + 3.0f &&
                        std::abs(normal_host[i] - n) <= 0.00001f,
                    "MatX expression does not match the semantic scalar reference");
    }
    // Warm-up has completed. Capture and replay need no RNG allocation or synchronization.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    test::cuda_ok(cudaStreamBeginCapture(stream.handle(), cudaStreamCaptureModeGlobal));
    (raw_view.tensor() = raw_generator).run(matx::cudaExecutor{stream.handle()});
    test::cuda_ok(cudaStreamEndCapture(stream.handle(), &graph));
    test::cuda_ok(cudaGraphInstantiate(&executable, graph, 0));
    test::cuda_ok(cudaGraphLaunch(executable, stream.handle()));
    test::cuda_ok(cudaGraphLaunch(executable, stream.handle()));
    test::cuda_ok(cudaMemcpyAsync(chunk_host.data(),
                                  raw_owner.data(),
                                  count * sizeof(std::uint32_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.handle()));
    test::ok(stream.synchronize());
    test::cuda_ok(cudaGraphExecDestroy(executable));
    test::cuda_ok(cudaGraphDestroy(graph));
    test::require(raw_host == chunk_host, "MatX graph replay changed the realization");
    // Reorder the source records and execute the same expression again.
    std::reverse(samples.begin(), samples.end());
    test::cuda_ok(cudaMemcpyAsync(device_samples,
                                  samples.data(),
                                  count * sizeof(Sample),
                                  cudaMemcpyHostToDevice,
                                  stream.handle()));
    (raw_view.tensor() = raw_generator).run(matx::cudaExecutor{stream.handle()});
    test::cuda_ok(cudaMemcpyAsync(chunk_host.data(),
                                  raw_owner.data(),
                                  count * sizeof(std::uint32_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.handle()));
    test::ok(stream.synchronize());
    for (std::size_t i = 0; i < count; ++i)
      test::require(chunk_host[i] == raw_host[count - i - 1],
                    "MatX entity reordering changed a draw identity");
  }
}  // namespace
int main() {
  return test::run([] {
    host_setup();
    gpu_expression();
  });
}
