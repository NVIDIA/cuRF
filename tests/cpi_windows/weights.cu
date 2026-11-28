// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Window test tool: the device weights and records the PC/RD cores build.
 *
 * Reads cases from stdin, one per line: `doppler|taper FAMILY NBAR SIDELOBE_DB
 * BETA N`, followed for custom by its N coefficients. A doppler case plans and prepares a
 * RangeDoppler core over N pulses and reads back its f32 window. A taper case prepares a
 * PulseCompression core with a complex, non-palindromic unit-magnitude N-sample reference tx and
 * reads back the time-domain filter. Sample i must be conj(tx[n]) w[n] with
 * n = N-1-i (w from taper_weights, within 1e-6), so a lost conjugate or
 * reversal fails here; the weight reported for n is Re(filter[N-1-n] tx[n]),
 * which also differs from w unless both hold. Each case prints one JSON line
 * with the weights, the core's TaperRecord and the host planning time, or the
 * refusal. check_windows.py compares them with SciPy.
 *
 * A taper case then also writes a second code into tx and calls rebuild_filter
 * (a new phase code at a re-arm): the time-domain filter and the matched
 * spectrum must equal, bit for bit, those of a fresh core prepared with the
 * second code.
 */
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <curf/core/allocator.hpp>
#include <curf/core/completion.hpp>
#include <curf/core/tensor.hpp>
#include <iostream>
#include <memory>
#include <numbers>
#include <pulse_doppler/pc_rd.hpp>
#include <sstream>
#include <string>
#include <vector>

namespace {
  using namespace curf;
  using namespace curf::dsp;
  using namespace curf::radio;

  void require(bool condition, const char* message) {
    if (!condition) {
      std::fprintf(stderr, "window tool: %s\n", message);
      std::exit(2);
    }
  }

  void ok(Status status, const char* what) {
    if (!is_ok(status)) {
      std::fprintf(stderr, "window tool: %s: %s\n", what, status.message ? status.message : "");
      std::exit(2);
    }
  }

  // A dense role of the described layout; an empty layout stays absent.
  Tensor allocate(MemoryPool& pool, const Stream& stream, DType type, const TensorLayout& layout) {
    Tensor value;
    if (!layout.rank) return value;
    ok(Tensor::allocate(pool, type, {layout.shape.data(), layout.rank}, stream, value), "allocate");
    ok(value.record_use(stream), "record use");
    return value;
  }

  // A quadratic-phase code: unit magnitude, complex and not palindromic.
  std::vector<c64> quadratic_code(long n, double a, double b) {
    std::vector<c64> code(static_cast<std::size_t>(n));
    for (long i = 0; i < n; ++i) {
      const double cycles = std::fmod(a * double(i) * double(i) + b * double(i), 1.0);
      code[static_cast<std::size_t>(i)] =
          c64(static_cast<float>(std::cos(2 * std::numbers::pi * cycles)),
              static_cast<float>(std::sin(2 * std::numbers::pi * cycles)));
    }
    return code;
  }

  // Copy a code into TX on the test stream and wait: the cores run on that
  // nonblocking stream, which a legacy-stream cudaMemcpy would not order.
  void upload(const Tensor& tx, const std::vector<c64>& code, const Stream& stream) {
    ok(cuda_status(cudaMemcpyAsync(tx.data(),
                                   code.data(),
                                   code.size() * sizeof(c64),
                                   cudaMemcpyHostToDevice,
                                   stream.handle())),
       "TX copy");
    ok(stream.synchronize(), "TX copy wait");
  }

  Tensor workspace(MemoryPool& pool, const Stream& stream, std::size_t bytes) {
    Tensor value;
    if (!bytes) return value;
    const std::int64_t shape[] = {static_cast<std::int64_t>(bytes)};
    ok(Tensor::allocate(pool, DType::u8, shape, stream, value), "allocate workspace");
    ok(value.record_use(stream), "record use");
    return value;
  }

  PcStorage pc_storage(MemoryPool& pool, const Stream& stream, const PcRequirements& requirements) {
    const PcShape& shape = requirements.shape;
    PcStorage storage;
    storage.filter_time = allocate(pool, stream, DType::c64, shape.filter_time);
    storage.matched_spectrum = allocate(pool, stream, DType::c64, shape.matched_spectrum);
    storage.rx_pad = allocate(pool, stream, DType::c64, shape.rx_pad);
    storage.rx_fft = allocate(pool, stream, DType::c64, shape.rx_fft);
    storage.workspace = workspace(pool, stream, requirements.workspace_bytes);
    return storage;
  }

  // The time-domain filter, then the matched spectrum, as bytes.
  std::vector<unsigned char> filter_bytes(const PcStorage& storage) {
    const std::size_t time = storage.filter_time.layout().elements * sizeof(c64);
    const std::size_t spectrum = storage.matched_spectrum.layout().elements * sizeof(c64);
    std::vector<unsigned char> bytes(time + spectrum);
    ok(cuda_status(
           cudaMemcpy(bytes.data(), storage.filter_time.data(), time, cudaMemcpyDeviceToHost)),
       "PC filter copy");
    ok(cuda_status(cudaMemcpy(bytes.data() + time,
                              storage.matched_spectrum.data(),
                              spectrum,
                              cudaMemcpyDeviceToHost)),
       "PC spectrum copy");
    return bytes;
  }

  void print_record(const TaperRecord& record) {
    std::printf(
        ",\"record\":{\"family\":\"%.*s\",\"nbar\":%d,\"sidelobe_db\":%.17g,"
        "\"beta\":%.17g,\"coherent_gain\":%.17g,\"enbw_bins\":",
        static_cast<int>(taper_family_name(record.family).size()),
        taper_family_name(record.family).data(),
        record.nbar,
        record.sidelobe_db,
        record.beta,
        record.coherent_gain);
    if (std::isnan(record.enbw_bins))
      std::printf("null}");
    else
      std::printf("%.17g}", record.enbw_bins);
  }

  void print_weights(const std::vector<float>& weights) {
    std::printf(",\"weights\":[");
    for (std::size_t i = 0; i < weights.size(); ++i)
      std::printf("%s%.9g", i ? "," : "", static_cast<double>(weights[i]));
    std::printf("]");
  }

  // Plan, prepare and read back one core; a planning refusal is reported, not fatal.
  void run(MemoryPool& pool, const Stream& stream, bool doppler, const Taper& taper, long n) {
    std::printf("{\"n\":%ld", n);
    const auto start = std::chrono::steady_clock::now();
    std::vector<float> weights(static_cast<std::size_t>(n));
    TaperRecord record{};
    Status status;
    double plan_ms = 0;
    if (doppler) {
      RangeDoppler core;
      RdConfig config{1, n, 1};
      config.window = taper;
      RdRequirements requirements;
      status = core.plan(config, stream, requirements);
      plan_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                    .count();
      if (is_ok(status)) {
        const RdShape& shape = requirements.shape;
        RdStorage storage;
        storage.window = allocate(pool, stream, DType::f32, shape.window);
        storage.windowed_permuted = allocate(pool, stream, DType::c64, shape.windowed_permuted);
        storage.fft_permuted = allocate(pool, stream, DType::c64, shape.fft_permuted);
        storage.workspace = workspace(pool, stream, requirements.workspace_bytes);
        ok(core.prepare(storage), "RD prepare");
        ok(cuda_status(cudaMemcpy(weights.data(),
                                  storage.window.data(),
                                  weights.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost)),
           "RD window copy");
        ok(core.finish(), "RD finish");
        record = requirements.window;
      }
    } else {
      PulseCompression core;
      PcConfig config{1, 1, n, n};
      config.taper = taper;
      PcRequirements requirements;
      status = core.plan(config, stream, requirements);
      plan_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                    .count();
      if (is_ok(status)) {
        const std::int64_t tx_shape[] = {n};
        Tensor tx;
        ok(Tensor::allocate(pool, DType::c64, tx_shape, stream, tx), "allocate TX");
        ok(tx.record_use(stream), "record use");
        const std::vector<c64> code = quadratic_code(n, 0.37, 0.11);
        upload(tx, code, stream);
        PcStorage storage = pc_storage(pool, stream, requirements);
        ok(core.prepare(tx, storage), "PC prepare");
        std::vector<c64> filter(static_cast<std::size_t>(n));
        ok(cuda_status(cudaMemcpy(filter.data(),
                                  storage.filter_time.data(),
                                  filter.size() * sizeof(c64),
                                  cudaMemcpyDeviceToHost)),
           "PC filter copy");

        // A second code in the same TX, rebuilt, against a fresh core with that code.
        const std::vector<c64> second = quadratic_code(n, 0.21, 0.43);
        upload(tx, second, stream);
        ok(core.rebuild_filter(), "PC rebuild_filter");
        ok(stream.synchronize(), "PC rebuild wait");
        const std::vector<unsigned char> rebuilt = filter_bytes(storage);
        ok(core.finish(), "PC finish");
        {
          PulseCompression fresh;
          PcRequirements fresh_requirements;
          ok(fresh.plan(config, stream, fresh_requirements), "fresh PC plan");
          Tensor fresh_tx;
          ok(Tensor::allocate(pool, DType::c64, tx_shape, stream, fresh_tx), "allocate TX");
          ok(fresh_tx.record_use(stream), "record use");
          upload(fresh_tx, second, stream);
          const PcStorage fresh_storage = pc_storage(pool, stream, fresh_requirements);
          ok(fresh.prepare(fresh_tx, fresh_storage), "fresh PC prepare");
          require(filter_bytes(fresh_storage) == rebuilt,
                  "PC rebuilt filter differs from a fresh prepare's");
          ok(fresh.finish(), "fresh PC finish");
        }
        std::vector<double> reference(static_cast<std::size_t>(n));
        ok(taper_weights(taper, reference), "FP64 taper weights");
        for (long i = 0; i < n; ++i) {
          const std::size_t source = static_cast<std::size_t>(n - 1 - i);
          const std::complex<double> tx_value(code[source].real(), code[source].imag());
          const std::complex<double> value(filter[i].real(), filter[i].imag());
          const std::complex<double> expected = std::conj(tx_value) * reference[source];
          require(std::abs(value - expected) <= 1e-6,
                  "PC tapered filter is not conj(tx[N-1-i]) w[N-1-i]");
          const std::complex<double> weight = value * tx_value;
          require(std::abs(weight.imag()) <= 1e-6, "PC tapered filter recovers a complex weight");
          weights[source] = static_cast<float>(weight.real());
        }
        record = requirements.taper;
      }
    }
    std::printf(",\"plan_ms\":%.3f", plan_ms);
    if (!is_ok(status)) {
      std::printf(",\"error\":\"%s\"}\n", status.message ? status.message : "");
      return;
    }
    print_weights(weights);
    print_record(record);
    std::printf("}\n");
  }
}  // namespace

int main() {
  Stream stream;
  ok(Stream::create(0, stream), "stream");
  MemoryPool pool;
  ok(MemoryPool::create({Device::cuda, 0, 256u << 20}, pool), "pool");
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    std::istringstream fields(line);
    std::string kind, family;
    long nbar = 0, n = 0;
    double sidelobe_db = 0, beta = 0;
    require(static_cast<bool>(fields >> kind >> family >> nbar >> sidelobe_db >> beta >> n) &&
                (kind == "doppler" || kind == "taper") && n >= 1,
            "malformed case line");
    Taper taper;
    bool known = false;
    for (int value = 1; value <= static_cast<int>(TaperFamily::custom); ++value)
      if (taper_family_name(static_cast<TaperFamily>(value)) == family) {
        taper.family = static_cast<TaperFamily>(value);
        known = true;
      }
    require(known, "unknown family");
    taper.nbar = static_cast<std::int32_t>(nbar);
    taper.sidelobe_db = sidelobe_db;
    taper.beta = beta;
    if (taper.family == TaperFamily::custom) {
      auto coefficients = std::make_shared<std::vector<double>>(static_cast<std::size_t>(n));
      for (double& value : *coefficients)
        require(static_cast<bool>(fields >> value), "custom case lacks coefficients");
      taper.coefficients = std::move(coefficients);
    }
    run(pool, stream, kind == "doppler", taper, n);
    std::fflush(stdout);
  }
  return 0;
}
