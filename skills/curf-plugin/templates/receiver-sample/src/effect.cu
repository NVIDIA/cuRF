// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The cuRF side of the plug-in: an IReceiverEffect around model.hpp.
 *
 * DO NOT EDIT. Nothing in this file depends on the effect beyond model.hpp.
 *
 * The receive stage calls describe() once, when the pipeline is composed, and
 * apply() for every block. apply() launches one kernel thread per sample; each
 * calls plugin_model::apply_sample(). The effect takes and returns complex
 * float samples in sqrt(W) in the time domains (pulsed fast time and
 * dechirped FMCW), in place or into a separate output.
 */
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/signal/validation.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <exception>
#include <string>

#include "model.hpp"
#include "plugin_params.hpp"

namespace plugin_model {
  namespace {
    using namespace curf;

    constexpr ModelInfo metadata{PLUGIN_TYPE_NAME,
                                 "IReceiverEffect",
                                 1,
                                 0,
                                 0,
                                 ReusePolicy::immutable_model};

    constexpr std::uint32_t time_domains = (1u << static_cast<unsigned>(Domain::fast_time)) |
                                           (1u << static_cast<unsigned>(Domain::dechirped));

    // The layout of one block's samples and what every thread needs.
    struct Layout {
      std::size_t count;  // samples in the block
      std::int32_t windows, samples;
      std::int64_t first_window;
      double axis0_s, axis_step_s;
      std::uint64_t seed;
    };

    // One thread per sample, ordered [channel, window, sample].
    __global__ void effect_kernel(const c64* input,
                                  c64* output,
                                  Constants constants,
                                  Layout layout) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= layout.count) return;
      const std::size_t row = index / static_cast<std::size_t>(layout.samples);
      const std::int32_t sample = static_cast<std::int32_t>(index % layout.samples);
      const SampleContext at{static_cast<std::int32_t>(row / layout.windows),
                             layout.first_window + static_cast<std::int64_t>(row % layout.windows),
                             sample,
                             layout.axis0_s + sample * layout.axis_step_s,
                             layout.seed};
      const c64 value = input[index];
      const Sample result = apply_sample(constants, Sample{value.real(), value.imag()}, at);
      output[index] = {result.re, result.im};
    }

    class SampleEffect final : public IReceiverEffect {
     public:
      // Throws ParamError on invalid params and a Status when make_constants throws.
      explicit SampleEffect(const Params& params)
          : seed_(static_cast<std::uint64_t>(integer(params, "seed", 0))) {
        const Parameters parameters = read_parameters(params);
        try {
          constants_ = make_constants(parameters);
        } catch (const std::exception& error) {
          // The text must outlive this object, which the throw destroys.
          static std::string setup_message;
          setup_message = std::string("effect setup failed: ") + error.what();
          throw failure(StatusCode::invalid_argument, setup_message.c_str());
        }
        // What the effect makes of an exact zero, for describe().
        const Sample zero =
            apply_sample(constants_, Sample{0, 0}, SampleContext{0, 0, 0, 0, seed_});
        keeps_zero_ = zero.re == 0 && zero.im == 0;
      }

      ModelInfo info() const noexcept override { return metadata; }
      std::uint32_t domains() const noexcept override { return time_domains; }

      Status prepare(const RunContext& run) noexcept override {
        return run.device >= 0
                   ? success()
                   : failure(StatusCode::invalid_argument, "the effect needs a CUDA device");
      }

      // The output keeps the input's domain, unit, dtype and sample rate; the
      // noise and balance statistics are the model's.
      Status describe(const SignalDescription& in, SignalDescription& out) const noexcept override {
        if (in.dtype != DType::c64 || in.unit != SampleUnit::sqrt_w)
          return failure(StatusCode::not_supported, "the effect needs c64 sqrt(W) input");
        if (!(time_domains & (1u << static_cast<unsigned>(in.domain))))
          return failure(StatusCode::not_supported, "the effect needs time-domain samples");
        if (in.blank_count && !keeps_zero_)
          return failure(StatusCode::invalid_argument,
                         "the effect changes zero samples, so it must come before blanking");
        SignalStatistics result{};
        try {
          result = describe_output(constants_,
                                   SignalStatistics{in.noise_power,
                                                    in.noise_bandwidth_hz,
                                                    in.quantization_step,
                                                    in.sample_rate_hz,
                                                    in.proper_noise,
                                                    in.complex_linear,
                                                    in.dc_free});
        } catch (...) {
          return failure(StatusCode::internal, "describe_output failed");
        }
        if (!std::isfinite(result.noise_power) || result.noise_power < 0 ||
            !std::isfinite(result.noise_bandwidth_hz) || result.noise_bandwidth_hz < 0 ||
            !std::isfinite(result.quantization_step) || result.quantization_step < 0)
          return failure(StatusCode::invalid_argument,
                         "describe_output returned a negative or non-finite statistic");
        out = in;
        out.noise_power = result.noise_power;
        out.noise_bandwidth_hz = result.noise_bandwidth_hz;
        out.quantization_step = result.quantization_step;
        out.proper_noise = result.proper_noise;
        out.complex_linear = result.complex_linear;
        // An effect that turns zero into something else has added a DC term.
        out.dc_free = result.dc_free && keeps_zero_;
        return success();
      }

      Status apply(const PulseBlock& pulse,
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
          return failure(StatusCode::invalid_argument,
                         "the effect's input or output storage differs");
        const auto* source = static_cast<const c64*>(in.data.data);
        auto* destination = static_cast<c64*>(target.data);
        if (source != destination && source < destination + count && destination < source + count)
          return failure(StatusCode::invalid_argument,
                         "the effect's output partially overlaps its input");

        if (count) {
          const Layout layout{count,
                              header.n_win,
                              header.n_samp,
                              pulse.header.window_begin,
                              header.axis0,
                              header.axis_step,
                              seed_};
          effect_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, ctx.stream>>>(
              source,
              destination,
              constants_,
              layout);
          status = launch_status();
          if (!is_ok(status)) return status;
        }
        out.header = header;
        return success();
      }

     private:
      std::uint64_t seed_;
      Constants constants_{};
      bool keeps_zero_ = true;
    };

    Status create(void*, const Params& params, IModel*& out) noexcept {
      return create_model<SampleEffect>(out, params);
    }
  }  // namespace

  curf::Status register_model(curf::Registry& registry) noexcept {
    return registry.add_model({metadata, &schema, {nullptr, create, delete_model}, {}});
  }
}  // namespace plugin_model
