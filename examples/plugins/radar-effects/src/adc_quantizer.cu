// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief example.receiver.adc: a uniform mid-rise quantizer on the I and Q rails.
 *
 * Each rail is quantized to 2^bits levels spaced Delta = 2 * full_scale / 2^bits
 * apart, at (k + 1/2) Delta for k in [-2^(bits-1), 2^(bits-1) - 1]; values
 * beyond the outermost levels clip to them. The output stays c64 in sqrt(W),
 * holding the quantized values. For input noise much wider than Delta the
 * quantization error is uniform and independent of the signal, so the effect
 * adds Delta^2 / 12 per rail, Delta^2 / 6 complex, and keeps circular noise
 * circular. Clipping is not modeled in the description: choose full_scale
 * well above the signal and noise peaks.
 */
#include <cmath>
#include <cstdint>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/contracts/validation.hpp>
#include <curf/core/status.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <iterator>

#include "radar_effects.hpp"

namespace example::radar_effects {
  namespace {
    using namespace curf;

    constexpr ParamSchema bits_schema{.type = ParamType::integer,
                                      .description = param_string("Bits per rail, 1..24."),
                                      .has_minimum = true,
                                      .has_maximum = true,
                                      .minimum = {ParamKind::integer, {.integer = 1}},
                                      .maximum = {ParamKind::integer, {.integer = 24}}};
    constexpr ParamSchema full_scale_schema{
        .type = ParamType::real,
        .description = param_string("Peak amplitude of each rail in sqrt(W); positive."),
        .has_minimum = true,
        .minimum = {ParamKind::real, {.real = 0}}};
    constexpr ParamField fields[] = {
        {.name = param_string("bits"), .schema = &bits_schema, .required = true},
        {.name = param_string("full_scale"), .schema = &full_scale_schema, .required = true}};
    constexpr ParamSchema schema{
        .type = ParamType::object,
        .description =
            param_string("Uniform mid-rise IQ quantizer with clipping; c64 sqrt(W) out."),
        .fields = fields,
        .field_count = std::size(fields)};

    constexpr ModelInfo metadata{"example.receiver.adc",
                                 "IReceiverEffect",
                                 1,
                                 0,
                                 0,
                                 ReusePolicy::immutable_model};

    constexpr std::uint32_t time_domains = (1u << static_cast<unsigned>(Domain::fast_time)) |
                                           (1u << static_cast<unsigned>(Domain::dechirped));

    Status invalid(const char* message) noexcept {
      return failure(StatusCode::invalid_argument, message);
    }

    // Quantize one rail: level index floor(x / Delta), clipped to the code range.
    __device__ inline float quantize(float x, float delta, float lowest, float highest) {
      const float level = fminf(fmaxf(floorf(x / delta), lowest), highest);
      return (level + 0.5f) * delta;
    }

    __global__ void adc_kernel(const c64* input,
                               c64* output,
                               std::size_t count,
                               float delta,
                               float lowest,
                               float highest) {
      const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i >= count) return;
      const c64 sample = input[i];
      output[i] = {quantize(sample.real(), delta, lowest, highest),
                   quantize(sample.imag(), delta, lowest, highest)};
    }

    class AdcQuantizer final : public IReceiverEffect {
     public:
      // Reads bits and full_scale; throws ParamError.
      explicit AdcQuantizer(const Params& params) {
        const std::int64_t bits = integer(get(params, "bits"));
        const double full_scale = number(get(params, "full_scale"));
        require(bits >= 1 && bits <= 24 && full_scale > 0,
                "ADC needs 1..24 bits and a positive finite full_scale");
        delta_ = 2 * full_scale / std::ldexp(1.0, static_cast<int>(bits));
        lowest_ = static_cast<float>(-std::ldexp(1.0, static_cast<int>(bits - 1)));
        highest_ = static_cast<float>(std::ldexp(1.0, static_cast<int>(bits - 1)) - 1);
      }

      ModelInfo info() const noexcept override { return metadata; }
      std::uint32_t domains() const noexcept override { return time_domains; }

      Status prepare(const RunContext& run) noexcept override {
        return run.device >= 0 ? success() : invalid("ADC needs a CUDA device");
      }

      // Adds Delta^2 / 6 of uniform quantization noise. Quantizing a blanked
      // (exact zero) sample would give +-Delta/2, so the ADC comes before blanking.
      Status describe(const SignalDescription& in, SignalDescription& out) const noexcept override {
        if (in.dtype != DType::c64 || in.unit != SampleUnit::sqrt_w)
          return failure(StatusCode::not_supported, "ADC needs c64 sqrt(W) input");
        if (!(time_domains & (1u << static_cast<unsigned>(in.domain))))
          return failure(StatusCode::not_supported, "ADC needs time-domain samples");
        if (in.blank_count) return invalid("ADC must come before blanking");
        out = in;
        out.noise_power = in.noise_power + delta_ * delta_ / 6;
        return success();
      }

      // One thread per sample on ctx.stream; `out` may alias `in` exactly.
      Status apply(const PulseBlock&,
                   const SignalBlock& in,
                   SignalBlock& out,
                   const ExecCtx& ctx) const noexcept override {
        Status status = validate(in);
        if (!is_ok(status)) return status;
        const SignalBlockHeader& header = in.header;
        const std::size_t count = static_cast<std::size_t>(header.n_ch) *
                                  static_cast<std::size_t>(header.n_win) *
                                  static_cast<std::size_t>(header.n_samp);
        const TensorView& target = out.data;
        if (!ctx.stream || header.dtype != DType::c64 || header.unit != SampleUnit::sqrt_w ||
            in.data.device != Device::cuda || target.device != Device::cuda ||
            target.dtype != DType::c64 || target.rank != 3 || !target.data ||
            target.shape[0] != header.n_ch || target.shape[1] != header.n_win ||
            target.shape[2] != header.n_samp)
          return invalid("ADC input or output storage differs");
        const auto* source = static_cast<const c64*>(in.data.data);
        auto* destination = static_cast<c64*>(target.data);
        if (source != destination && source < destination + count && destination < source + count)
          return invalid("ADC output partially overlaps its input");

        if (count) {
          const std::size_t blocks = (count + 255) / 256;
          adc_kernel<<<static_cast<unsigned>(blocks), 256, 0, ctx.stream>>>(
              source,
              destination,
              count,
              static_cast<float>(delta_),
              lowest_,
              highest_);
          status = cuda_status(cudaGetLastError());
          if (!is_ok(status)) return status;
        }
        out.header = header;
        return success();
      }

     private:
      double delta_;  // level spacing, sqrt(W)
      float lowest_, highest_;
    };

    Status create(void*, const Params& params, IModel*& out) noexcept {
      return create_model<AdcQuantizer>(out, params);
    }
  }  // namespace

  curf::Status register_adc_quantizer(curf::Registry& registry) noexcept {
    return registry.add_model({metadata, &schema, {nullptr, create, delete_model}, {}});
  }
}  // namespace example::radar_effects
