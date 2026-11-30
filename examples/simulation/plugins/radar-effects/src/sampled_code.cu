// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief example.waveform.sampled_code: a real phase code as a sampled form (IWaveform).
 *
 * The smallest `sampled` waveform: chip j is the real value chips[j] on
 * [j, j + 1) * chip_duration_s, delivered as a table of `oversample` samples
 * per chip that synthesis interpolates. samples() evaluates the chips exactly,
 * as cuRF's phase-code waveform does. It has no spectrum(), so it serves
 * fast-time synthesis only. The physics tests compare it with the exact
 * phase-code form of the same chips.
 */
#include <cmath>
#include <cstdint>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/core/status.hpp>
#include <curf/simulator/runtime/executor.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <iterator>

#include "radar_effects.hpp"

namespace example::radar_effects {
  namespace {
    using namespace curf;

    // Chips per model; they travel to the kernels as one launch argument.
    constexpr std::size_t maximum_chips = 64;

    constexpr ParamSchema chip_schema{.type = ParamType::real};
    constexpr ParamSchema chips_schema{.type = ParamType::list,
                                       .description = param_string("Real chip values, at most 64."),
                                       .element = &chip_schema,
                                       .min_items = 1,
                                       .has_max_items = true,
                                       .max_items = maximum_chips};
    constexpr ParamSchema positive_schema{.type = ParamType::real,
                                          .description = param_string("Chip duration in seconds."),
                                          .has_minimum = true,
                                          .minimum = {ParamKind::real, {.real = 0}}};
    constexpr ParamSchema oversample_schema{
        .type = ParamType::integer,
        .description = param_string("Table samples per chip; >= 1."),
        .has_minimum = true,
        .minimum = {ParamKind::integer, {.integer = 1}}};
    constexpr ParamField fields[] = {
        {.name = param_string("chips"), .schema = &chips_schema, .required = true},
        {.name = param_string("chip_duration_s"), .schema = &positive_schema, .required = true},
        {.name = param_string("oversample"),
         .schema = &oversample_schema,
         .has_default = true,
         .default_value = {ParamKind::integer, {.integer = 8}}}};
    constexpr ParamSchema schema{
        .type = ParamType::object,
        .description = param_string("Real phase code delivered as samples."),
        .fields = fields,
        .field_count = std::size(fields)};

    constexpr ModelInfo metadata{"example.waveform.sampled_code",
                                 "IWaveform",
                                 1,
                                 0,
                                 0,
                                 ReusePolicy::immutable_model};

    Status invalid(const char* message) noexcept {
      return failure(StatusCode::invalid_argument, message);
    }

    struct Code {
      double chips[maximum_chips];
      std::int32_t count;
      double chip_duration_s;
    };

    // Read the chips and their duration; throws ParamError.
    Code read_code(const Params& params) {
      const ParamList chips = list(get(params, "chips"), 1, maximum_chips);
      Code code{};
      code.count = static_cast<std::int32_t>(chips.size);
      code.chip_duration_s = number(get(params, "chip_duration_s"));
      for (std::int32_t j = 0; j < code.count; ++j) code.chips[j] = number(chips.data[j]);
      require(code.chip_duration_s > 0, "sampled_code parameters are out of range");
      return code;
    }

    // Table sample m is chip m / oversample; integer division keeps every
    // chip edge exact.
    __global__ void table_kernel(Code code, std::int64_t oversample, c64* out, std::int64_t count) {
      const std::int64_t m = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (m >= count) return;
      out[m] = {static_cast<float>(code.chips[m / oversample]), 0.0F};
    }

    // The chip at i / rate. A sample within a few ULPs of a chip edge is
    // snapped onto it, as cuRF's phase-code sampler does.
    __global__ void sample_kernel(Code code, double rate_hz, c64* out, std::int64_t count) {
      const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i >= count) return;
      double chip = static_cast<double>(i) / (rate_hz * code.chip_duration_s);
      const double nearest = nearbyint(chip);
      if (fabs(chip - nearest) <= 8 * 2.220446049250313e-16 * fmax(1.0, fabs(chip))) chip = nearest;
      const double value = chip >= 0 && chip < code.count ? code.chips[static_cast<int>(chip)] : 0;
      out[i] = {static_cast<float>(value), 0.0F};
    }

    unsigned blocks(std::int64_t count) { return static_cast<unsigned>((count + 127) / 128); }

    class SampledCode final : public IWaveform {
     public:
      // Throws ParamError on invalid params.
      explicit SampledCode(const Params& params)
          : code_(read_code(params)), oversample_(integer(params, "oversample", 8)) {
        require(oversample_ >= 1 && oversample_ <= 1 << 20,
                "sampled_code parameters are out of range");
        table_count_ = code_.count * oversample_;
      }

      ModelInfo info() const noexcept override { return metadata; }

      Status prepare(const RunContext& run) noexcept override {
        if (prepared_) return invalid("sampled_code is already prepared");
        const std::int64_t shape[] = {table_count_};
        Status status = prepare_tensor(run, DType::c64, Device::cuda, shape, table_);
        Stream stream;
        if (is_ok(status)) status = prepare_stream(run, stream);
        if (!is_ok(status)) return status;
        table_kernel<<<blocks(table_count_), 128, 0, stream.handle()>>>(
            code_,
            oversample_,
            static_cast<c64*>(table_.data()),
            table_count_);
        status = cuda_status(cudaGetLastError());
        if (is_ok(status)) status = stream.synchronize();
        prepared_ = is_ok(status);
        return status;
      }

      std::int32_t count() const noexcept override { return 1; }

      WaveformInfo describe(std::uint32_t) const noexcept override {
        return {WaveformKind::pulsed,
                WaveformPhasePolicy::reset,
                code_.count * code_.chip_duration_s,
                1 / code_.chip_duration_s,
                0};
      }

      Status form(std::uint32_t id, WaveformForm& out) const noexcept override {
        if (id) return invalid("sampled_code has only ID zero");
        double energy_s = 0;
        for (std::int32_t j = 0; j < code_.count; ++j)
          energy_s += code_.chips[j] * code_.chips[j] * code_.chip_duration_s;
        WaveformForm value{};
        value.family = WaveformFamily::sampled;
        value.sample_origin_s = 0;
        value.support_end_s = code_.count * code_.chip_duration_s;
        value.energy_s = energy_s;
        value.bandwidth_hz = 1 / code_.chip_duration_s;
        value.sampled = {static_cast<double>(oversample_) / code_.chip_duration_s,
                         0,
                         table_count_,
                         prepared_ ? static_cast<const c64*>(table_.data()) : nullptr};
        out = value;
        return success();
      }

      Status samples(std::uint32_t id,
                     double sample_rate_hz,
                     TensorView out,
                     const ExecCtx& ctx) const noexcept override {
        if (!prepared_ || id || !ctx.stream || !(sample_rate_hz > 0) || out.rank != 1 ||
            out.dtype != DType::c64 || out.device != Device::cuda || (out.shape[0] && !out.data))
          return invalid("sampled_code sample request differs");
        if (out.shape[0])
          sample_kernel<<<blocks(out.shape[0]), 128, 0, ctx.stream>>>(code_,
                                                                      sample_rate_hz,
                                                                      static_cast<c64*>(out.data),
                                                                      out.shape[0]);
        return cuda_status(cudaGetLastError());
      }

      Status spectrum(std::uint32_t,
                      const TensorView&,
                      TensorView,
                      const ExecCtx&) const noexcept override {
        return failure(StatusCode::not_supported, "sampled_code has no spectrum");
      }

      Status phase(std::uint32_t,
                   const TensorView&,
                   TensorView,
                   const ExecCtx&) const noexcept override {
        return failure(StatusCode::not_supported, "sampled_code is a pulsed waveform");
      }

     private:
      Code code_;
      std::int64_t oversample_;
      std::int64_t table_count_;
      Tensor table_;
      bool prepared_ = false;
    };

    Status create(void*, const Params& params, IModel*& out) noexcept {
      return create_model<SampledCode>(out, params);
    }
  }  // namespace

  curf::Status register_sampled_code(curf::Registry& registry) noexcept {
    return registry.add_model({metadata, &schema, {nullptr, create, delete_model}, {}});
  }
}  // namespace example::radar_effects
