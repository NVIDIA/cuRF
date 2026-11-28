// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief example.waveform.nlfm: a tangent-FM nonlinear chirp (IWaveform).
 *
 * The pulse s(t) = exp(i phi(t)) on [0, T) sweeps the instantaneous frequency
 *   f(t) = (B / 2) tan(beta (2t/T - 1)) / tan(beta),
 * from -B/2 to +B/2, slowly near the band center and fast near its edges, so
 * its spectrum is tapered without amplitude weighting. Integrating f gives
 *   phi(t) = -(pi B T) / (2 beta tan(beta)) ln(cos(beta (2t/T - 1)) / cos(beta)),
 * which is zero at both ends. The model hands synthesis a `sampled` form: a
 * table at oversample * sample_rate_hz filled by its own kernel at prepare.
 * samples() and spectrum() evaluate the exact law (spectrum by Gauss-Legendre
 * quadrature), so pulse compression uses the exact matched filter.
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

    constexpr double pi = 3.141592653589793238462643383279502884;

    constexpr ParamSchema positive_schema{.type = ParamType::real,
                                          .description = param_string("Positive and finite."),
                                          .has_minimum = true,
                                          .minimum = {ParamKind::real, {.real = 0}}};
    constexpr ParamSchema beta_schema{
        .type = ParamType::real,
        .description =
            param_string("Tangent-FM shape beta in (0, pi/2) rad; larger is more nonlinear."),
        .has_minimum = true,
        .minimum = {ParamKind::real, {.real = 0}}};
    constexpr ParamSchema oversample_schema{
        .type = ParamType::integer,
        .description = param_string("Table samples per receive sample; at least 2."),
        .has_minimum = true,
        .minimum = {ParamKind::integer, {.integer = 2}}};
    constexpr ParamField fields[] = {
        {.name = param_string("sample_rate_hz"), .schema = &positive_schema, .required = true},
        {.name = param_string("duration_s"), .schema = &positive_schema, .required = true},
        {.name = param_string("bandwidth_hz"), .schema = &positive_schema, .required = true},
        {.name = param_string("beta_rad"),
         .schema = &beta_schema,
         .has_default = true,
         .default_value = {ParamKind::real, {.real = 1.2}}},
        {.name = param_string("oversample"),
         .schema = &oversample_schema,
         .has_default = true,
         .default_value = {ParamKind::integer, {.integer = 8}}}};
    constexpr ParamSchema schema{
        .type = ParamType::object,
        .description = param_string("Tangent-FM pulse delivered as samples."),
        .fields = fields,
        .field_count = std::size(fields)};

    constexpr ModelInfo metadata{"example.waveform.nlfm",
                                 "IWaveform",
                                 1,
                                 0,
                                 0,
                                 ReusePolicy::immutable_model};

    Status invalid(const char* message) noexcept {
      return failure(StatusCode::invalid_argument, message);
    }

    // Duration T (s), bandwidth B (Hz) and shape beta (rad) of the sweep.
    struct Law {
      double duration_s, bandwidth_hz, beta_rad;
    };

    // s(t) = exp(i phi(t)) on [0, T), zero elsewhere.
    __device__ inline c128 pulse(const Law& law, double t) {
      if (!(t >= 0) || t >= law.duration_s) return {0, 0};
      const double x = law.beta_rad * (2 * t / law.duration_s - 1);
      const double scale =
          -pi * law.bandwidth_hz * law.duration_s / (2 * law.beta_rad * tan(law.beta_rad));
      const double phase_rad = scale * (log(cos(x)) - log(cos(law.beta_rad)));
      double sine = 0, cosine = 0;
      sincos(phase_rad, &sine, &cosine);
      return {cosine, sine};
    }

    // Sample i of s at origin 0 and the given rate (the table or receive grid).
    __global__ void sample_kernel(Law law, double rate_hz, c64* out, std::int64_t count) {
      const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i >= count) return;
      const c128 value = pulse(law, static_cast<double>(i) / rate_hz);
      out[i] = {static_cast<float>(value.real()), static_cast<float>(value.imag())};
    }

    // W(nu) = integral over [0, T) of s(t) exp(-i 2 pi nu t) dt. The integrand
    // phase changes at |f(t) - nu| <= B/2 + |nu| cycles/s, so panels of at
    // most 1/8 cycle each, with 16-point Gauss-Legendre per panel, resolve it.
    __global__ void spectrum_kernel(Law law,
                                    const double* frequencies,
                                    c64* out,
                                    std::int64_t count) {
      const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i >= count) return;
      constexpr double nodes[]{0.0950125098376374402,
                               0.281603550779258913,
                               0.458016777657227386,
                               0.617876244402643748,
                               0.755404408355003034,
                               0.865631202387831744,
                               0.944575023073232576,
                               0.989400934991649933};
      constexpr double weights[]{0.189450610455068496,
                                 0.182603415044923589,
                                 0.169156519395002538,
                                 0.149595988816576732,
                                 0.124628971255533872,
                                 0.0951585116824927848,
                                 0.0622535239386478929,
                                 0.0271524594117540949};
      const double nu = frequencies[i];
      const double rate = 0.5 * law.bandwidth_hz + fabs(nu);
      const std::int64_t panels =
          static_cast<std::int64_t>(fmax(1.0, ceil(8 * rate * law.duration_s)));
      const double width = law.duration_s / static_cast<double>(panels);

      c128 sum{0, 0};
      for (std::int64_t panel = 0; panel < panels; ++panel) {
        const double center = (static_cast<double>(panel) + 0.5) * width;
        for (int j = 0; j < 8; ++j)
          for (int sign = -1; sign <= 1; sign += 2) {
            const double t = center + sign * nodes[j] * (width / 2);
            double sine = 0, cosine = 0;
            sincos(-2 * pi * nu * t, &sine, &cosine);
            sum += (width / 2 * weights[j]) * pulse(law, t) * c128{cosine, sine};
          }
      }
      out[i] = {static_cast<float>(sum.real()), static_cast<float>(sum.imag())};
    }

    unsigned blocks(std::int64_t count) { return static_cast<unsigned>((count + 127) / 128); }

    class NlfmWaveform final : public IWaveform {
     public:
      // Reads the sweep and the table rate; throws ParamError.
      explicit NlfmWaveform(const Params& params)
          : law_{number(get(params, "duration_s")),
                 number(get(params, "bandwidth_hz")),
                 real(params, "beta_rad", 1.2)} {
        const double sample_rate_hz = number(get(params, "sample_rate_hz"));
        const std::int64_t oversample = integer(params, "oversample", 8);
        const double table_samples =
            law_.duration_s * sample_rate_hz * static_cast<double>(oversample);
        require(sample_rate_hz > 0 && law_.duration_s > 0 && law_.bandwidth_hz > 0 &&
                    law_.beta_rad > 0 && law_.beta_rad < pi / 2 && oversample >= 2 &&
                    table_samples >= 1 && table_samples <= 1 << 26,
                "nlfm parameters are out of range");
        table_rate_hz_ = sample_rate_hz * static_cast<double>(oversample);
        // Table nodes m / rate for m in [0, M) cover [0, T).
        table_count_ = static_cast<std::int64_t>(std::ceil(law_.duration_s * table_rate_hz_));
      }

      ModelInfo info() const noexcept override { return metadata; }

      // Fill the table once on the setup stream and wait for it.
      Status prepare(const RunContext& run) noexcept override {
        if (prepared_) return invalid("nlfm is already prepared");
        const std::int64_t shape[] = {table_count_};
        Status status = prepare_tensor(run, DType::c64, Device::cuda, shape, table_);
        Stream stream;
        if (is_ok(status)) status = prepare_stream(run, stream);
        if (!is_ok(status)) return status;
        sample_kernel<<<blocks(table_count_), 128, 0, stream.handle()>>>(
            law_,
            table_rate_hz_,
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
                law_.duration_s,
                law_.bandwidth_hz,
                0};
      }

      // Unit amplitude on [0, T): energy T.
      Status form(std::uint32_t id, WaveformForm& out) const noexcept override {
        if (id) return invalid("nlfm has only ID zero");
        WaveformForm value{};
        value.family = WaveformFamily::sampled;
        value.sample_origin_s = 0;
        value.support_end_s = law_.duration_s;
        value.energy_s = law_.duration_s;
        value.bandwidth_hz = law_.bandwidth_hz;
        value.sampled = {table_rate_hz_,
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
          return invalid("nlfm sample request differs");
        if (out.shape[0])
          sample_kernel<<<blocks(out.shape[0]), 128, 0, ctx.stream>>>(law_,
                                                                      sample_rate_hz,
                                                                      static_cast<c64*>(out.data),
                                                                      out.shape[0]);
        return cuda_status(cudaGetLastError());
      }

      Status spectrum(std::uint32_t id,
                      const TensorView& frequency_hz,
                      TensorView out,
                      const ExecCtx& ctx) const noexcept override {
        if (!prepared_ || id || !ctx.stream || frequency_hz.rank != 1 || out.rank != 1 ||
            frequency_hz.dtype != DType::f64 || out.dtype != DType::c64 ||
            frequency_hz.device != Device::cuda || out.device != Device::cuda ||
            frequency_hz.shape[0] != out.shape[0] ||
            (out.shape[0] && (!out.data || !frequency_hz.data)))
          return invalid("nlfm spectrum request differs");
        if (out.shape[0])
          spectrum_kernel<<<blocks(out.shape[0]), 128, 0, ctx.stream>>>(
              law_,
              static_cast<const double*>(frequency_hz.data),
              static_cast<c64*>(out.data),
              out.shape[0]);
        return cuda_status(cudaGetLastError());
      }

      Status phase(std::uint32_t,
                   const TensorView&,
                   TensorView,
                   const ExecCtx&) const noexcept override {
        return failure(StatusCode::not_supported, "nlfm is a pulsed waveform");
      }

     private:
      Law law_;
      double table_rate_hz_;
      std::int64_t table_count_ = 0;
      Tensor table_;
      bool prepared_ = false;
    };

    Status create(void*, const Params& params, IModel*& out) noexcept {
      return create_model<NlfmWaveform>(out, params);
    }
  }  // namespace

  curf::Status register_nlfm_waveform(curf::Registry& registry) noexcept {
    return registry.add_model({metadata, &schema, {nullptr, create, delete_model}, {}});
  }
}  // namespace example::radar_effects
