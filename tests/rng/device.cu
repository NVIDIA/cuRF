// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <curand_kernel.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <curf/core/rng.hpp>
#include <curf/core/tensor.hpp>
#include <limits>
#include <vector>

#include "support.hpp"

namespace {
  using namespace curf;
  using namespace curf::rng;

  struct PrimitiveInput {
    Words counter;
    std::uint64_t key;
  };
  struct PrimitiveOutput {
    Words actual;
    Words reference;
  };
  struct Result {
    std::uint32_t raw;
    std::uint32_t reference;
    float uniform;
    float normal;
    bool valid;
  };
  __global__ void primitive_kernel(const PrimitiveInput* inputs,
                                   PrimitiveOutput* outputs,
                                   std::size_t count) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto input = inputs[i];
    const auto reference = curand_Philox4x32_10(
        make_uint4(input.counter.v[0], input.counter.v[1], input.counter.v[2], input.counter.v[3]),
        make_uint2(static_cast<std::uint32_t>(input.key),
                   static_cast<std::uint32_t>(input.key >> 32)));
    outputs[i] = {philox4x32_10(input.counter, input.key),
                  {{reference.x, reference.y, reference.z, reference.w}}};
  }
  __global__ void semantic_kernel(const Sample* samples, Result* results, std::size_t count) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto sample = samples[i];
    Result result{};
    result.valid = raw(sample.key, sample.index, result.raw) &&
                   uniform(sample.key, sample.index, result.uniform) &&
                   normal(sample.key, sample.index, result.normal);
    Words counter{};
    std::uint32_t lane = 0;
    if (counter_for(sample.key, sample.index, counter, lane)) {
      const auto reference =
          curand_Philox4x32_10(make_uint4(counter.v[0], counter.v[1], counter.v[2], counter.v[3]),
                               make_uint2(static_cast<std::uint32_t>(sample.key.k0),
                                          static_cast<std::uint32_t>(sample.key.k0 >> 32)));
      const std::uint32_t words[]{reference.x, reference.y, reference.z, reference.w};
      result.reference = words[lane];
    }
    results[i] = result;
  }
  Tensor bytes(MemoryPool& pool, const Stream& stream, std::size_t count) {
    Tensor tensor;
    test::ok(Tensor::allocate(pool,
                              DType::u8,
                              std::array<std::int64_t, 1>{static_cast<std::int64_t>(count)},
                              stream,
                              tensor));
    test::ok(tensor.record_use(stream));
    return tensor;
  }
  void primary_reference(MemoryPool& pool, const Stream& stream) {
    std::vector<PrimitiveInput> inputs;
    for (const auto& answer : rng_test::kKnownAnswers)
      inputs.push_back({answer.counter, answer.key});
    // Exercise every counter bit and key bit against the installed primary
    // implementation. No expected vector is generated with the candidate.
    for (int bit = 0; bit < 128; ++bit) {
      PrimitiveInput input{{{0, 0, 0, 0}}, 0xfedcba9876543210ULL};
      input.counter.v[bit / 32] = std::uint32_t{1} << (bit % 32);
      inputs.push_back(input);
    }
    for (int bit = 0; bit < 64; ++bit)
      inputs.push_back(
          {{{0x10203040U, 0x50607080U, 0x90a0b0c0U, 0xd0e0f000U}}, std::uint64_t{1} << bit});
    std::vector<PrimitiveOutput> host(inputs.size());
    auto input_owner = bytes(pool, stream, inputs.size() * sizeof(PrimitiveInput));
    auto output_owner = bytes(pool, stream, host.size() * sizeof(PrimitiveOutput));
    test::cuda_ok(cudaMemcpyAsync(input_owner.data(),
                                  inputs.data(),
                                  inputs.size() * sizeof(PrimitiveInput),
                                  cudaMemcpyHostToDevice,
                                  stream.handle()));
    primitive_kernel<<<static_cast<unsigned int>((inputs.size() + 63) / 64),
                       64,
                       0,
                       stream.handle()>>>(static_cast<const PrimitiveInput*>(input_owner.data()),
                                          static_cast<PrimitiveOutput*>(output_owner.data()),
                                          inputs.size());
    test::cuda_ok(cudaGetLastError());
    test::cuda_ok(cudaMemcpyAsync(host.data(),
                                  output_owner.data(),
                                  host.size() * sizeof(PrimitiveOutput),
                                  cudaMemcpyDeviceToHost,
                                  stream.handle()));
    test::ok(stream.synchronize());
    for (std::size_t i = 0; i < host.size(); ++i) {
      test::require(rng_test::equal(host[i].actual, host[i].reference),
                    "device Philox differs from the installed cuRAND primary implementation");
      test::require(
          rng_test::equal(philox4x32_10(inputs[i].counter, inputs[i].key), host[i].reference),
          "host Philox differs from the installed cuRAND primary implementation");
      if (i < rng_test::kKnownAnswers.size())
        test::require(rng_test::equal(host[i].actual, rng_test::kKnownAnswers[i].result),
                      "device Philox differs from a primary known-answer vector");
    }
  }
  void semantic_partitions(MemoryPool& pool, const Stream& stream) {
    constexpr std::size_t count = 4099;
    std::vector<Sample> samples(count);
    for (std::size_t i = 0; i < count; ++i) samples[i] = rng_test::sample(i);
    // Last records exercise legal maxima and two invalid bounds on device.
    samples[count - 3] = {make_key(~std::uint64_t{0}, ~std::uint64_t{0}, ~std::uint64_t{0}),
                          {std::numeric_limits<std::int64_t>::max(), 0xffffffffU, kMaxDrawIndex}};
    samples[count - 2].index.transmission_id = -1;
    samples[count - 1].index.draw_index = kMaxDrawIndex + 1;
    auto input_owner = bytes(pool, stream, count * sizeof(Sample));
    auto full_owner = bytes(pool, stream, count * sizeof(Result));
    auto split_owner = bytes(pool, stream, count * sizeof(Result));
    auto* device_samples = static_cast<Sample*>(input_owner.data());
    auto* full = static_cast<Result*>(full_owner.data());
    auto* split = static_cast<Result*>(split_owner.data());
    test::cuda_ok(cudaMemcpyAsync(device_samples,
                                  samples.data(),
                                  count * sizeof(Sample),
                                  cudaMemcpyHostToDevice,
                                  stream.handle()));
    semantic_kernel<<<static_cast<unsigned int>((count + 255) / 256), 256, 0, stream.handle()>>>(
        device_samples,
        full,
        count);
    test::cuda_ok(cudaGetLastError());
    // Different launch sizes, chunks and launch order, with repeated halos.
    constexpr std::size_t chunk = 137;
    for (std::size_t end = count; end > 0;) {
      const auto start = end > chunk ? end - chunk : 0;
      const auto length = end - start;
      semantic_kernel<<<static_cast<unsigned int>((length + 31) / 32), 32, 0, stream.handle()>>>(
          device_samples + start,
          split + start,
          length);
      test::cuda_ok(cudaGetLastError());
      end = start;
    }
    std::vector<Result> host(count);
    std::vector<Result> partitioned(count);
    test::cuda_ok(cudaMemcpyAsync(host.data(),
                                  full,
                                  count * sizeof(Result),
                                  cudaMemcpyDeviceToHost,
                                  stream.handle()));
    test::cuda_ok(cudaMemcpyAsync(partitioned.data(),
                                  split,
                                  count * sizeof(Result),
                                  cudaMemcpyDeviceToHost,
                                  stream.handle()));
    test::ok(stream.synchronize());
    for (std::size_t i = 0; i < count; ++i) {
      const auto& candidate = host[i];
      const auto& changed = partitioned[i];
      test::require(candidate.valid == changed.valid && candidate.raw == changed.raw &&
                        candidate.uniform == changed.uniform && candidate.normal == changed.normal,
                    "a launch partition changed the semantic realization");
      if (i >= count - 2) {
        test::require(!candidate.valid, "device accepted an invalid RNG identity");
        continue;
      }
      std::uint32_t raw_host = 0;
      float uniform_host = 0;
      float normal_host = 0;
      test::require(raw(samples[i].key, samples[i].index, raw_host) &&
                        uniform(samples[i].key, samples[i].index, uniform_host) &&
                        normal(samples[i].key, samples[i].index, normal_host),
                    "host semantic draw failed");
      test::require(candidate.raw == candidate.reference && candidate.raw == raw_host &&
                        candidate.uniform == uniform_host,
                    "raw or uniform host/device realization differs");
      test::require(std::abs(candidate.normal - normal_host) <= 0.00001f,
                    "normal host/device transform exceeds the predeclared absolute bound");
      if (i + 193 < count - 3)
        test::require(
            candidate.raw == host[i + 193].raw && candidate.normal == host[i + 193].normal,
            "repeated halo identity changed on device");
    }
  }
}  // namespace
int main() {
  return test::run([] {
    curf::Stream stream;
    test::ok(curf::Stream::create(0, stream));
    curf::MemoryPool pool;
    test::ok(curf::MemoryPool::create({curf::Device::cuda, 0, 32 * 1024 * 1024}, pool));
    primary_reference(pool, stream);
    semantic_partitions(pool, stream);
  });
}
