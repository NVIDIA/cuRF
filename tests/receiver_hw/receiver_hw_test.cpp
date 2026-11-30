// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Receiver hardware effects (docs/explanation/simulation/physics/receiver-hardware.md).
 *
 * Each check is one ctest (receiver_hw.<check>). The effects are created through their
 * registered schemas and factories, described, prepared and applied to small GPU blocks; FP64
 * host references (reference.hpp) give the expected values. The simulation's receiver models
 * supply the thermal-noise and gain descriptions.
 *
 * Usage: curf_receiver_hw_test CHECK
 */
#include <algorithm>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <random>

#include "reference.hpp"
#include "src/adc.hpp"
#include "src/filter.hpp"
#include "support.hpp"

namespace receiver_hw_test {
  namespace {
    constexpr const char* kStc = "curf.receiver_hw.stc";
    constexpr const char* kFilter = "curf.receiver_hw.filter";
    constexpr const char* kAdc = "curf.receiver_hw.adc";
    constexpr double kFs = 1.0e8;

    std::vector<cfloat> gaussian(std::size_t count, double deviation, std::uint64_t seed) {
      std::mt19937_64 engine(seed);
      std::normal_distribution<double> normal(0.0, deviation);
      std::vector<cfloat> values(count);
      for (cfloat& value : values)
        value = {static_cast<float>(normal(engine)), static_cast<float>(normal(engine))};
      return values;
    }

    // Every field of two descriptions is equal.
    bool same(const SignalDescription& a, const SignalDescription& b) {
      return a.domain == b.domain && a.unit == b.unit && a.dtype == b.dtype &&
             a.noise_power == b.noise_power && a.noise_bandwidth_hz == b.noise_bandwidth_hz &&
             a.sample_rate_hz == b.sample_rate_hz && a.quantization_step == b.quantization_step &&
             a.fd_fourier_scale_s == b.fd_fourier_scale_s &&
             a.fd_noise_interval_s == b.fd_noise_interval_s && a.proper_noise == b.proper_noise &&
             a.complex_linear == b.complex_linear && a.dc_free == b.dc_free &&
             a.gate_enabled == b.gate_enabled && a.gate_s.begin_s == b.gate_s.begin_s &&
             a.gate_s.end_s == b.gate_s.end_s && a.blanks_s == b.blanks_s &&
             a.blank_count == b.blank_count;
    }

    const receiver_hw::Filter& as_filter(const IReceiverEffect& effect) {
      const auto* value = dynamic_cast<const receiver_hw::Filter*>(&effect);
      require(value != nullptr, "the filter model is a receiver_hw::Filter");
      return *value;
    }

    std::string family_yaml(const std::string& family, int order, bool compensate = true) {
      return "{family: " + family + ", order: " + std::to_string(order) +
             (compensate ? "" : ", compensate_delay: false") + "}";
    }

    // Families and orders of the filter response check: every family at 1, 5 and 10.
    const std::vector<std::pair<std::string, int>>& filter_cases() {
      static const std::vector<std::pair<std::string, int>> cases = {{"butterworth", 1},
                                                                     {"butterworth", 5},
                                                                     {"butterworth", 10},
                                                                     {"chebyshev1", 1},
                                                                     {"chebyshev1", 5},
                                                                     {"chebyshev1", 10},
                                                                     {"bessel", 1},
                                                                     {"bessel", 5},
                                                                     {"bessel", 10}};
      return cases;
    }

    // Test reference of one filter case at the default cutoff 0.45 fs.
    Prototype prototype(const std::string& family, int order) {
      return Prototype(family, order, 0.45 * kFs, family == "chebyshev1" ? 0.5 : 0);
    }

    // ---------------------------------------------------------------------------------------
    // Thermal-noise bandwidth
    // ---------------------------------------------------------------------------------------

    // Without noise_bandwidth_hz the time domains use the sample rate and record it; an authored
    // bandwidth is used and recorded; rms records the sample rate; FD keeps its own noise
    // bandwidth.
    void thermal_noise_bandwidth() {
      Models models;
      const double kt = kBoltzmann * 290 * 2;
      auto noise_power = [](double variance) {
        const double scale = static_cast<double>(static_cast<float>(std::sqrt(variance / 2)));
        return 2 * scale * scale;
      };
      for (const Domain domain : {Domain::fast_time, Domain::dechirped}) {
        const IReceiverEffect& implicit =
            models.create("curf.simulation.receiver.thermal_noise",
                          "{noise: {mode: hardware, temperature_k: 290, noise_factor: 2}}");
        const SignalDescription a = described(implicit, description(domain, kFs));
        require(a.noise_bandwidth_hz == kFs, "default bandwidth recorded as the sample rate");
        require(a.noise_power == noise_power(kt * kFs), "default bandwidth is the sample rate");
        const IReceiverEffect& authored =
            models.create("curf.simulation.receiver.thermal_noise",
                          "{noise: {mode: hardware, temperature_k: 290, noise_factor: 2, "
                          "noise_bandwidth_hz: 2.5e7}}");
        const SignalDescription b = described(authored, description(domain, kFs));
        require(b.noise_bandwidth_hz == 2.5e7, "authored bandwidth recorded");
        require(b.noise_power == noise_power(kt * 2.5e7), "authored bandwidth unchanged");
        const IReceiverEffect& rms =
            models.create("curf.simulation.receiver.thermal_noise",
                          "{noise: {mode: rms, complex_rms_sqrt_w: 1.0e-6}}");
        const SignalDescription r = described(rms, description(domain, kFs));
        require(r.noise_bandwidth_hz == kFs, "rms noise records the sample rate");
        require(r.sample_rate_hz == kFs, "the sample rate passes through");
      }
      // Without a sample rate and a bandwidth, time-domain hardware noise is refused.
      const IReceiverEffect& implicit =
          models.create("curf.simulation.receiver.thermal_noise",
                        "{noise: {mode: hardware, temperature_k: 290}}");
      SignalDescription none = description(Domain::fast_time, kFs);
      none.sample_rate_hz = 0;
      SignalDescription out{};
      refused(implicit.describe(none, out), "sample rate", "no bandwidth and no sample rate");
      // FD: unchanged; the stream's noise bandwidth is used and kept.
      const IReceiverEffect& fd = models.create("curf.simulation.receiver.thermal_noise",
                                                "{noise: {mode: hardware, temperature_k: 290}}");
      SignalDescription stepped = description(Domain::fd_stepped, 0);
      stepped.noise_bandwidth_hz = 3.0e6;
      const SignalDescription f = described(fd, stepped);
      require(f.noise_bandwidth_hz == 3.0e6 && f.sample_rate_hz == 0, "FD unchanged");
      require(f.noise_power == noise_power(kBoltzmann * 290 * 3.0e6), "FD noise power");
    }

    // ---------------------------------------------------------------------------------------
    // STC
    // ---------------------------------------------------------------------------------------

    // Per-sample gain against FP64 within 2e-6, including R <= 0, the power law, the cap and unit
    // gain; a window whose slice holds an older transmission takes the gain of its own window time.
    void stc_gain() {
      Models models;
      const double range = 3000, exponent = 3.5, cap_db = 40;
      IReceiverEffect& effect =
          models.create(kStc, "{range_m: 3000, exponent: 3.5, max_attenuation_db: 40}");
      Block block;
      block.channels = 2;
      block.windows = 3;
      block.samples = 4000;
      block.axis0 = -1.0e-6;  // the first samples precede the transmission: R <= 0
      block.axis_step = 1 / kFs;
      // Window 2 hears multiple-time-around echoes; its gain still follows its own time.
      block.since_tx_s = {0.0, 2.0e-6, 25.0e-6};
      block.build();
      const SignalDescription in = description(Domain::fast_time, kFs);
      const SignalDescription out = described(effect, in);
      require(same(in, out), "the description is unchanged");
      models.prepare(effect);
      std::vector<cfloat> values(block.count(), cfloat(0.75F, -1.25F));
      const std::vector<cfloat> result = apply(effect, block, values);
      const double floor = std::pow(10.0, -cap_db / 10);
      int capped = 0, unit = 0, law = 0;
      for (int ch = 0; ch < block.channels; ++ch)
        for (int w = 0; w < block.windows; ++w)
          for (int n = 0; n < block.samples; ++n) {
            const double t =
                block.since_tx_s[static_cast<std::size_t>(w)] + block.axis0 + n * block.axis_step;
            const double r = kSpeedOfLight * t / 2;
            const double g =
                r <= 0 ? floor : std::max(std::min(1.0, std::pow(r / range, exponent)), floor);
            capped += g == floor;
            unit += g == 1;
            law += g > floor && g < 1;
            const std::size_t i =
                (static_cast<std::size_t>(ch) * block.windows + w) * block.samples + n;
            const std::complex<double> expected = std::sqrt(g) * std::complex<double>(0.75, -1.25);
            const std::complex<double> got(result[i].real(), result[i].imag());
            require(std::abs(got - expected) <= 2e-6 * std::abs(expected),
                    "sample " + std::to_string(i) + " gain differs");
          }
      require(capped > 0 && unit > 0 && law > 1000,
              "the gain sweep covers the cap, unit gain and the law");
    }

    // A receive-only window (NominalTx -1, no nominal transmission row) had no transmission to
    // trigger the STC: it passes with unit gain while the other windows are attenuated.
    void stc_receive_only() {
      Models models;
      IReceiverEffect& effect = models.create(kStc, "{range_m: 3000}");
      described(effect, description(Domain::fast_time, kFs));
      models.prepare(effect);
      Block block;
      block.windows = 3;
      block.samples = 2000;
      block.axis_step = 1 / kFs;
      block.since_tx_s = {2.0e-6, 2.0e-6, 2.0e-6};
      block.build();
      block.receive_only(1);
      const std::vector<cfloat> values(block.count(), cfloat(0.75F, -1.25F));
      const std::vector<cfloat> result = apply(effect, block, values);
      const std::size_t n = static_cast<std::size_t>(block.samples);
      require(std::memcmp(result.data() + n, values.data() + n, n * sizeof(cfloat)) == 0,
              "a receive-only window passes unchanged");
      require(std::memcmp(result.data(), result.data() + 2 * n, n * sizeof(cfloat)) == 0 &&
                  result[0] != values[0],
              "the transmitting windows are attenuated alike");
    }

    // The gate passes through; noise, quantization, FD and dechirped are refused with the effect
    // named.
    void stc_order() {
      Models models;
      IReceiverEffect& effect = models.create(kStc, "{range_m: 1000}");
      SignalDescription gated = description(Domain::fast_time, kFs);
      gated.gate_enabled = true;
      gated.gate_s = {1e-6, 2e-6};
      const SignalDescription out = described(effect, gated);
      require(out.gate_enabled && out.gate_s.begin_s == 1e-6 && out.gate_s.end_s == 2e-6,
              "the gate is unaffected");
      SignalDescription result{};
      refused(effect.describe(description(Domain::fast_time, kFs, 1e-12), result),
              "stc: acts on the incident signal",
              "stc after noise");
      SignalDescription quantized = description(Domain::fast_time, kFs);
      quantized.quantization_step = 1e-6;
      refused(effect.describe(quantized, result),
              "stc: the input is already quantized",
              "stc after the ADC");
      refused(effect.describe(description(Domain::fd_stepped, 0), result), "stc:", "stc in FD");
      refused(effect.describe(description(Domain::dechirped, kFs), result),
              "stc:",
              "stc on dechirped samples");
      // Bistatic: the STC law is monostatic, so a bistatic stream is refused.
      SignalDescription bistatic = description(Domain::fast_time, kFs);
      bistatic.geometry = LinkGeometry::bistatic;
      refused(effect.describe(bistatic, result),
              "bistatic geometry does not support stc yet",
              "bistatic: stc on a bistatic stream");
      // The geometry refusal comes first, even for a stream that is also out of order.
      SignalDescription noisy_bistatic = description(Domain::fast_time, kFs, 1e-12);
      noisy_bistatic.geometry = LinkGeometry::bistatic;
      refused(effect.describe(noisy_bistatic, result),
              "bistatic geometry does not support stc yet",
              "bistatic: stc on a noisy bistatic stream");
      models.refuse(kStc, "{}", "range_m");
      models.refuse(kStc, "{range_m: 0}", "$.range_m: value must be greater than the minimum");
      models.refuse(kStc,
                    "{range_m: 10, exponent: 0}",
                    "$.exponent: value must be greater than the minimum");
    }

    // ---------------------------------------------------------------------------------------
    // Filter
    // ---------------------------------------------------------------------------------------

    // The prototypes follow scipy.signal analog=True to 1e-9 (the plug-in's design and the
    // test reference both).
    void filter_scipy() {
      for (const ScipyRow& row : kScipyRows) {
        receiver_hw::FilterSpec spec;
        const std::string family = row.family;
        spec.family = family == "butterworth"  ? receiver_hw::FilterFamily::butterworth
                      : family == "chebyshev1" ? receiver_hw::FilterFamily::chebyshev1
                                               : receiver_hw::FilterFamily::bessel;
        spec.order = row.order;
        spec.cutoff_hz = 0.3;
        spec.ripple_db = family == "chebyshev1" ? 0.5 : 0;
        std::vector<complex> poles;
        ok(receiver_hw::analog_poles(spec, poles));
        const Prototype reference(family, row.order, 0.3, spec.ripple_db);
        const std::string name = family + " " + std::to_string(row.order);
        if (row.f < 0) {
          double delay = 0;
          for (const complex& p : poles) delay -= (1.0 / p).real();
          require(std::abs(delay - row.re) <= 1e-9 * row.re,
                  name + ": group delay differs from scipy");
          require(std::abs(reference.group_delay() - row.re) <= 1e-9 * row.re,
                  name + ": reference group delay differs from scipy");
          continue;
        }
        const complex expected(row.re, row.im);
        const complex got = receiver_hw::analog_response(poles, 2 * kPi * row.f);
        require(std::abs(got - expected) <= 1e-9 * std::max(std::abs(expected), 1e-3),
                name + ": response differs from scipy at f = " + std::to_string(row.f));
        require(std::abs(reference(2 * kPi * row.f) - expected) <=
                    1e-9 * std::max(std::abs(expected), 1e-3),
                name + ": reference differs from scipy at f = " + std::to_string(row.f));
      }
    }

    // The effect's response, from its impulse response on the GPU, on a dense off-grid sweep (64
    // points per grid step) matches H(f) for |f| <= 0.48 fs where |H| > 1e-3: magnitude within 1e-4
    // relative, phase within 1e-4 rad.
    void filter_response() {
      for (const auto& [family, order] : filter_cases()) {
        Models models;
        IReceiverEffect& effect = models.create(kFilter, family_yaml(family, order));
        described(effect, description(Domain::fast_time, kFs));
        const receiver_hw::FilterDesign& design = as_filter(effect).design();
        const std::size_t m = design.grid;
        const std::int64_t lead = design.lead;
        const Prototype reference = prototype(family, order);
        const double tau0 = reference.group_delay();
        models.prepare(effect);
        const std::string name = family + " " + std::to_string(order);

        // The impulse response: the whole kernel lies inside the window.
        Block block;
        block.samples = static_cast<int>(m + 64);
        block.axis_step = 1 / kFs;
        block.build();
        const std::int64_t position = lead + 32;
        std::vector<cfloat> impulse(block.count(), cfloat(0, 0));
        impulse[static_cast<std::size_t>(position)] = {1, 0};
        const std::vector<cfloat> y = apply(effect, block, impulse);
        std::vector<complex> g(m);
        for (std::size_t i = 0; i < m; ++i) {
          const cfloat v = y[static_cast<std::size_t>(position - lead) + i];
          g[i] = complex(v.real(), v.imag());
        }

        // G(f_j) = sum_i g_i exp(-j 2 pi f_j (i - lead)) at f_j = j fs / (64 M).
        constexpr std::size_t density = 64;
        const std::size_t points = density * m;
        std::vector<complex> twiddle(points);
        for (std::size_t j = 0; j < points; ++j)
          twiddle[j] =
              std::polar(1.0, -2 * kPi * static_cast<double>(j) / static_cast<double>(points));
        std::size_t checked = 0;
        double worst_magnitude = 0, worst_phase = 0, worst_f = 0;
        for (std::size_t j = 0; j < points; ++j) {
          double cycles = static_cast<double>(j) / static_cast<double>(points);
          if (cycles >= 0.5) cycles -= 1;
          if (std::abs(cycles) > 0.48) continue;
          const double f = cycles * kFs;
          const complex expected = reference(2 * kPi * f) * std::polar(1.0, 2 * kPi * f * tau0);
          if (std::abs(expected) <= 1e-3) continue;
          complex sum = 0;
          for (std::size_t i = 0; i < m; ++i) sum += g[i] * twiddle[(j * i) % points];
          sum *= std::polar(1.0, 2 * kPi * cycles * static_cast<double>(lead));
          const double magnitude = std::abs(std::abs(sum) / std::abs(expected) - 1);
          const double phase = std::abs(std::arg(sum / expected));
          if (std::max(magnitude, phase) > std::max(worst_magnitude, worst_phase)) worst_f = cycles;
          worst_magnitude = std::max(worst_magnitude, magnitude);
          worst_phase = std::max(worst_phase, phase);
          ++checked;
        }
        require(checked > 32 * density, name + ": too few frequencies checked");
        require(worst_magnitude <= 1e-4 && worst_phase <= 1e-4,
                name + ": magnitude error " + std::to_string(worst_magnitude) + ", phase error " +
                    std::to_string(worst_phase) + " (worst near f = " + std::to_string(worst_f) +
                    " fs)");
        std::printf("%s: M = %zu, %zu frequencies, magnitude %.1e, phase %.1e\n",
                    name.c_str(),
                    m,
                    checked,
                    worst_magnitude,
                    worst_phase);
      }
    }

    // The output equals the FP64 linear convolution of the zero-extended window with the applied
    // (tapered) kernel, within 1e-6 of the window's peak magnitude (several segments per window).
    void filter_convolution() {
      for (const auto& [family, order] :
           std::vector<std::pair<std::string, int>>{{"butterworth", 5},
                                                    {"chebyshev1", 10},
                                                    {"bessel", 1}}) {
        for (const bool compensate : {true, false}) {
          Models models;
          IReceiverEffect& effect = models.create(kFilter, family_yaml(family, order, compensate));
          described(effect, description(Domain::fast_time, kFs));
          const receiver_hw::FilterDesign& design = as_filter(effect).design();
          const Prototype reference = prototype(family, order);
          const std::vector<double> kernel =
              applied_kernel(reference,
                             design.grid,
                             kFs,
                             compensate ? reference.group_delay() : 0,
                             design.lead);
          models.prepare(effect);
          Block block;
          block.channels = 2;
          block.windows = 3;
          block.samples = static_cast<int>(2 * design.segment + design.grid / 2 + 7);
          block.axis_step = 1 / kFs;
          block.build();
          const std::vector<cfloat> x = gaussian(block.count(), 1.0, 11);
          const std::vector<cfloat> y = apply(effect, block, x);
          const std::int64_t n_samples = block.samples;
          for (int row = 0; row < block.channels * block.windows; ++row) {
            const std::size_t base = static_cast<std::size_t>(row) * block.samples;
            const std::vector<std::complex<double>> expected =
                linear_convolution(kernel, design.lead, x.data() + base, n_samples);
            double peak = 0;
            for (const std::complex<double>& value : expected)
              peak = std::max(peak, std::abs(value));
            for (std::int64_t n = 0; n < n_samples; ++n) {
              const cfloat got = y[base + static_cast<std::size_t>(n)];
              const double error = std::abs(std::complex<double>(got.real(), got.imag()) -
                                            expected[static_cast<std::size_t>(n)]);
              require(error <= 1e-6 * peak,
                      family + " " + std::to_string(order) + (compensate ? "" : " uncompensated") +
                          ": convolution error " + std::to_string(error / peak) +
                          " of the peak at sample " + std::to_string(n));
            }
          }
        }
      }
    }

    // Short windows (at most M - 1 samples) use the half-length transform; rows are processed
    // in chunks whose scratch fits the call's max_bytes work limit, with the same output
    // bitwise; a limit below one batch of transforms is refused.
    void filter_chunks() {
      Models models;
      IReceiverEffect& effect = models.create(kFilter, "{family: chebyshev1, order: 5}");
      described(effect, description(Domain::fast_time, kFs));
      const receiver_hw::FilterDesign& design = as_filter(effect).design();
      const Prototype reference = prototype("chebyshev1", 5);
      const std::vector<double> kernel =
          applied_kernel(reference, design.grid, kFs, reference.group_delay(), design.lead);
      models.prepare(effect);
      Block block;
      block.windows = 600;
      block.samples = 100;
      block.axis_step = 1 / kFs;
      block.build();
      const std::vector<cfloat> x = gaussian(block.count(), 1.0, 17);
      const std::vector<cfloat> whole = apply(effect, block, x);
      // FP64 linear convolution of the first rows with the applied kernel.
      const std::int64_t n_samples = block.samples;
      for (int row = 0; row < 4; ++row) {
        const std::size_t base = static_cast<std::size_t>(row) * block.samples;
        const std::vector<std::complex<double>> expected =
            linear_convolution(kernel, design.lead, x.data() + base, n_samples);
        double peak = 0;
        for (const std::complex<double>& value : expected) peak = std::max(peak, std::abs(value));
        for (std::int64_t n = 0; n < n_samples; ++n) {
          const cfloat got = whole[base + static_cast<std::size_t>(n)];
          require(std::abs(std::complex<double>(got.real(), got.imag()) -
                           expected[static_cast<std::size_t>(n)]) <= 1e-6 * peak,
                  "short windows: convolution differs at row " + std::to_string(row));
        }
      }
      // A 2 MiB limit holds one batch of 128 half-length transforms: five chunks.
      WorkLimits limits{std::numeric_limits<std::int64_t>::max(),
                        std::numeric_limits<std::int64_t>::max(),
                        std::int64_t{2} << 20};
      const Stream stream = make_stream();
      block.upload_input(x);
      SignalBlock out = block.output_block();
      ExecCtx ctx = context(stream.handle());
      ctx.limits = &limits;
      ok(effect.apply(block.pulse, block.signal, out, ctx));
      ok(stream.synchronize());
      const std::vector<cfloat> chunked = block.download(block.output);
      require(std::memcmp(whole.data(), chunked.data(), whole.size() * sizeof(cfloat)) == 0,
              "chunked rows differ from one pass");
      limits.max_bytes = std::int64_t{1} << 20;
      const Status status = effect.apply(block.pulse, block.signal, out, ctx);
      require(status.code == StatusCode::work_limit, "scratch above max_bytes is a work limit");
    }

    void filter_workspace() {
      Models models;
      constexpr const char* config = "{family: chebyshev1, order: 10, cutoff_hz: 100000}";
      IReceiverEffect& effect = models.create(kFilter, config);
      described(effect, description(Domain::fast_time, kFs));
      models.prepare(effect);
      const PoolStats before = models.device_stats();
      require(before.live_allocations == 1 && before.leased_bytes > 256,
              "the two receiver FFT plans must share one pooled workspace");

      const auto exercise = [&](int samples) {
        Block block;
        block.windows = 2;
        block.samples = samples;
        block.axis_step = 1 / kFs;
        block.build();
        std::vector<cfloat> impulse(block.count()), zero(block.count());
        impulse[samples - 1] = cfloat{1.f, 0.f};
        const std::vector<cfloat> original = apply(effect, block, impulse);
        require(original != zero, "the filter must retain a nonzero impulse response");
        require(apply(effect, block, zero) == zero, "filter overlap crossed a block boundary");
        return original;
      };
      const int long_row = static_cast<int>(2 * as_filter(effect).design().grid);
      const std::vector<cfloat> short_before = exercise(16);
      const std::vector<cfloat> long_before = exercise(long_row);

      auto* collection = dynamic_cast<ICollectionStart*>(&effect);
      require(collection != nullptr, "the receiver filter supports collection restart");
      const CollectionStart start{};
      ok(collection->check_collection_start(start));
      ok(collection->apply_collection_start(start));
      require(exercise(16) == short_before && exercise(long_row) == long_before,
              "collection restart changed filtering");
      const PoolStats after = models.device_stats();
      require(after.live_allocations == before.live_allocations &&
                  after.leased_bytes == before.leased_bytes,
              "filter execution or collection restart changed pooled workspace");

      Models constrained;
      IReceiverEffect& refused_effect = constrained.create(kFilter, config);
      described(refused_effect, description(Domain::fast_time, kFs));
      PoolStats rejected{};
      const Status status =
          constrained.try_prepare(refused_effect, before.leased_bytes - 256, &rejected);
      require(!rejected.live_allocations && !rejected.leased_bytes,
              "failed filter setup retained a pooled lease");
      require(status.code == StatusCode::work_limit,
              "receiver FFT workspace must be refused below its device budget");
    }

    // The power centroid of a band-limited pulse stays put within 0.02 samples with compensation
    // and moves by tau0 fs without it.
    void filter_delay() {
      for (const auto& [family, order] : filter_cases()) {
        for (const bool compensate : {true, false}) {
          Models models;
          IReceiverEffect& effect = models.create(kFilter, family_yaml(family, order, compensate));
          described(effect, description(Domain::fast_time, kFs));
          const receiver_hw::FilterDesign& design = as_filter(effect).design();
          models.prepare(effect);
          Block block;
          block.samples = static_cast<int>(4 * design.grid + 256);
          block.axis_step = 1 / kFs;
          block.build();
          const double center = block.samples / 2.0 + 0.3, width = 12;
          std::vector<cfloat> pulse(block.count());
          for (int n = 0; n < block.samples; ++n)
            pulse[static_cast<std::size_t>(n)] = {
                static_cast<float>(std::exp(-0.5 * std::pow((n - center) / width, 2))),
                0};
          const std::vector<cfloat> y = apply(effect, block, pulse);
          auto centroid = [&](const std::vector<cfloat>& v) {
            double weighted = 0, total = 0;
            for (int n = 0; n < block.samples; ++n) {
              const double power =
                  std::norm(std::complex<double>(v[static_cast<std::size_t>(n)].real(),
                                                 v[static_cast<std::size_t>(n)].imag()));
              weighted += n * power;
              total += power;
            }
            return weighted / total;
          };
          const double shift = centroid(y) - centroid(pulse);
          const double expected = compensate ? 0 : prototype(family, order).group_delay() * kFs;
          require(std::abs(shift - expected) <= 0.02,
                  family + " " + std::to_string(order) + (compensate ? "" : " uncompensated") +
                      ": centroid moved " + std::to_string(shift) + " samples, expected " +
                      std::to_string(expected));
        }
      }
    }

    // White noise of variance s^2 comes out with variance s^2 sum_n g_n^2 within 1 % (10^6 samples
    // away from the window edges); the description has that power and the applied kernel's ENBW fs
    // sum_n g_n^2, to 1e-12.
    void filter_noise() {
      for (const auto& [family, order] :
           std::vector<std::pair<std::string, int>>{{"butterworth", 5},
                                                    {"chebyshev1", 5},
                                                    {"bessel", 10}}) {
        Models models;
        IReceiverEffect& effect = models.create(kFilter, family_yaml(family, order));
        const double variance = 2.0;  // complex variance s^2 (unit per quadrature)
        const SignalDescription out =
            described(effect, description(Domain::fast_time, kFs, variance));
        const receiver_hw::FilterDesign& design = as_filter(effect).design();
        const Prototype reference = prototype(family, order);
        const std::vector<double> kernel =
            applied_kernel(reference, design.grid, kFs, reference.group_delay(), design.lead);
        double gain = 0;
        for (const double g : kernel) gain += g * g;
        const std::string name = family + " " + std::to_string(order);
        require(std::abs(out.noise_power - variance * gain) <= 1e-12 * variance * gain,
                name + ": described noise power differs");
        require(std::abs(out.noise_bandwidth_hz - kFs * gain) <= 1e-12 * kFs * gain,
                name + ": described ENBW differs");
        models.prepare(effect);
        Block block;
        block.samples = static_cast<int>(std::max<std::size_t>(20000, 4 * design.grid));
        const std::size_t edge = design.grid;
        const std::size_t kept = static_cast<std::size_t>(block.samples) - 2 * edge;
        block.windows = static_cast<int>((1000000 + kept - 1) / kept);
        block.axis_step = 1 / kFs;
        block.build();
        const std::vector<cfloat> x = gaussian(block.count(), 1.0, 23);
        const std::vector<cfloat> y = apply(effect, block, x);
        double sum = 0;
        std::size_t count = 0;
        for (int w = 0; w < block.windows; ++w)
          for (std::size_t n = edge; n < edge + kept; ++n) {
            const cfloat v = y[static_cast<std::size_t>(w) * block.samples + n];
            sum += std::norm(std::complex<double>(v.real(), v.imag()));
            ++count;
          }
        require(count >= 1000000, "the noise check uses 10^6 samples");
        const double measured = sum / static_cast<double>(count);
        require(std::abs(measured / (variance * gain) - 1) <= 0.01,
                name + ": output noise variance " + std::to_string(measured) + ", expected " +
                    std::to_string(variance * gain));
      }
    }

    // Noise not white at fs is refused; white noise and noise-free input pass.
    void filter_bandwidth_check() {
      Models models;
      IReceiverEffect& effect = models.create(kFilter, "{}");
      SignalDescription colored = description(Domain::fast_time, kFs, 1e-12);
      colored.noise_bandwidth_hz = 0.5 * kFs;
      SignalDescription out{};
      refused(effect.describe(colored, out),
              "the filter sets the receiver bandwidth",
              "colored input noise");
      colored.noise_bandwidth_hz = kFs * (1 + 1e-10);
      ok(effect.describe(colored, out));
      SignalDescription quiet = description(Domain::fast_time, kFs);
      quiet.noise_bandwidth_hz = 1;
      ok(effect.describe(quiet, out));
    }

    // Refusals of family, order, cutoff, ripple, quantized input and domain.
    void filter_refusals() {
      Models models;
      models.refuse(kFilter, "{family: elliptic}", "family");
      models.refuse(kFilter, "{order: 0}", "order");
      models.refuse(kFilter, "{order: 11}", "order");
      models.refuse(kFilter, "{family: butterworth, ripple_db: 1}", "filter: ripple_db applies");
      models.refuse(kFilter, "{family: bessel, ripple_db: 1}", "filter: ripple_db applies");
      models.refuse(kFilter,
                    "{family: chebyshev1, ripple_db: 0}",
                    "$.ripple_db: value must be greater than the minimum");
      models.refuse(kFilter,
                    "{cutoff_hz: 0}",
                    "$.cutoff_hz: value must be greater than the minimum");
      SignalDescription out{};
      refused(models.create(kFilter, "{cutoff_hz: 5.0e7}")
                  .describe(description(Domain::fast_time, kFs), out),
              "filter: cutoff_hz must be between 0 and half",
              "cutoff at fs / 2");
      refused(models.create(kFilter, "{cutoff_hz: 6.0e7}")
                  .describe(description(Domain::fast_time, kFs), out),
              "filter: cutoff_hz must be between 0 and half",
              "cutoff above fs / 2");
      IReceiverEffect& effect = models.create(kFilter, "{}");
      SignalDescription quantized = description(Domain::fast_time, kFs);
      quantized.quantization_step = 1e-6;
      refused(effect.describe(quantized, out),
              "filter: the input is already quantized",
              "filter after the ADC");
      refused(effect.describe(description(Domain::fd_stepped, 0), out), "filter:", "filter in FD");
      ok(effect.describe(description(Domain::dechirped, kFs), out));
      // Without a sample rate there is nothing to design against.
      refused(models.create(kFilter, "{}").describe(description(Domain::fast_time, 0), out),
              "filter: needs the signal's sample rate",
              "the filter without a sample rate");
    }

    // A constant input passes unchanged within 1e-5 away from the window edges.
    void filter_dc() {
      for (const auto& [family, order] : filter_cases()) {
        Models models;
        IReceiverEffect& effect = models.create(kFilter, family_yaml(family, order));
        described(effect, description(Domain::dechirped, kFs));
        const receiver_hw::FilterDesign& design = as_filter(effect).design();
        models.prepare(effect);
        Block block;
        block.domain = Domain::dechirped;
        block.windows = 2;
        block.samples = static_cast<int>(3 * design.grid);
        block.axis_step = 1 / kFs;
        block.build();
        const cfloat constant(0.6F, -0.8F);
        const std::vector<cfloat> y =
            apply(effect, block, std::vector<cfloat>(block.count(), constant));
        for (int w = 0; w < block.windows; ++w)
          for (std::size_t n = design.grid; n < 2 * design.grid; ++n) {
            const cfloat v = y[static_cast<std::size_t>(w) * block.samples + n];
            require(std::abs(std::complex<double>(v.real() - constant.real(),
                                                  v.imag() - constant.imag())) <= 1e-5,
                    family + " " + std::to_string(order) + ": DC gain differs from one");
          }
      }
    }

    // ---------------------------------------------------------------------------------------
    // ADC
    // ---------------------------------------------------------------------------------------

    struct Quantized {
      std::vector<cfloat> output;
      double step = 0;
      int bits = 0;
    };

    // Describe an ADC on noise power `noise`, prepare and apply it to `x` (one channel per
    // block row set).
    Quantized quantize(Models& models,
                       const std::string& yaml,
                       double noise,
                       Block& block,
                       const std::vector<cfloat>& x) {
      IReceiverEffect& effect = models.create(kAdc, yaml);
      const SignalDescription out =
          described(effect, description(block.domain, block.sample_rate(), noise));
      models.prepare(effect);
      return {apply(effect, block, x),
              out.quantization_step,
              dynamic_cast<const receiver_hw::Adc&>(effect).bits()};
    }

    // The reference code of one component: rint(x / step) in FP64, ties to even, clamped.
    double reference_code(float x, double step, int bits, bool& clipped) {
      const double code = std::nearbyint(static_cast<double>(x) / step);
      const double highest = std::ldexp(1.0, bits - 1) - 1, lowest = -std::ldexp(1.0, bits - 1);
      clipped = code > highest || code < lowest;
      return std::clamp(code, lowest, highest);
    }

    // For every output component y, rint(y / step) is the reference code: with a dyadic step (noise
    // ranging, step 0.125) including exact ties at +-0.5, +-1.5 and +-2.5 LSB (ties to even: 0,
    // +-2, +-2), and with a non-dyadic step (full scale 0.3 sqrt(W)), at 2, 8, 14 and 24 bits,
    // clipping included.
    void adc_codes() {
      Models models;
      for (const int bits : {2, 8, 14, 24}) {
        for (const bool dyadic : {true, false}) {
          Block block;
          block.channels = 2;
          block.windows = 4;
          block.samples = 50000;
          block.build();
          const double deviation = 0.5, full_scale = 0.3;
          const double step = dyadic ? deviation / 4 : full_scale / std::ldexp(1.0, bits - 1);
          // Noise ranging at 4 LSB on the described noise, with data 40x stronger; or a
          // full-scale tone of noise that clips at about two deviations.
          std::vector<cfloat> x =
              gaussian(block.count(), dyadic ? 40 * deviation : full_scale / 2, 5 + bits);
          const float s = static_cast<float>(step);
          x[0] = {1.5F * s, -1.5F * s};
          x[1] = {2.5F * s, -2.5F * s};
          x[2] = {0.5F * s, -0.5F * s};
          const std::string yaml =
              dyadic ? "{bits: " + std::to_string(bits) + "}"
                     : "{bits: " + std::to_string(bits) + ", full_scale_sqrt_w: 0.3}";
          const Quantized q = quantize(models, yaml, 2 * deviation * deviation, block, x);
          const std::string name =
              std::to_string(bits) + " bits, " + (dyadic ? "dyadic" : "non-dyadic") + " step";
          require(std::abs(q.step - step) <= 1e-15 * step, name + ": step");
          int exponent = 0;
          require(dyadic || std::frexp(q.step, &exponent) != 0.5, "the step is not a power of two");
          auto code_of = [&](float y) { return std::nearbyint(static_cast<double>(y) / q.step); };
          for (std::size_t i = 0; i < x.size(); ++i)
            for (int part = 0; part < 2; ++part) {
              const float in = part ? x[i].imag() : x[i].real();
              const float out = part ? q.output[i].imag() : q.output[i].real();
              bool clipped = false;
              const double expected = reference_code(in, q.step, bits, clipped);
              require(code_of(out) == expected,
                      name + ": component " + std::to_string(i) + " code " +
                          std::to_string(code_of(out)) + " differs from " +
                          std::to_string(expected));
            }
          if (dyadic && bits >= 8) {
            require(code_of(q.output[0].real()) == 2 && code_of(q.output[0].imag()) == -2,
                    "ties at +-1.5 LSB go to +-2");
            require(code_of(q.output[1].real()) == 2 && code_of(q.output[1].imag()) == -2,
                    "ties at +-2.5 LSB go to +-2");
            require(code_of(q.output[2].real()) == 0 && code_of(q.output[2].imag()) == 0,
                    "ties at +-0.5 LSB go to 0");
          }
        }
      }
    }

    // Gaussian input with s_q = 4 step: error variance step^2 / 12 within 1 %, mean within 0.01
    // step, per quadrature over 10^6 samples.
    void adc_error() {
      Models models;
      Block block;
      block.windows = 100;
      block.samples = 10000;
      block.build();
      const double deviation = 1.0e-3;
      const std::vector<cfloat> x = gaussian(block.count(), deviation, 31);
      const Quantized q = quantize(models, "{noise_lsb: 4}", 2 * deviation * deviation, block, x);
      require(std::abs(q.step - deviation / 4) <= 1e-15 * deviation, "step = s_q / 4");
      for (int part = 0; part < 2; ++part) {
        double sum = 0, square = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
          const double e = part ? static_cast<double>(q.output[i].imag()) - x[i].imag()
                                : static_cast<double>(q.output[i].real()) - x[i].real();
          sum += e;
          square += e * e;
        }
        const double n = static_cast<double>(x.size());
        const double mean = sum / n, variance = square / n - mean * mean;
        require(std::abs(mean) <= 0.01 * q.step, "error mean exceeds 0.01 LSB");
        require(std::abs(variance / (q.step * q.step / 12) - 1) <= 0.01,
                "error variance " + std::to_string(variance / (q.step * q.step)) + " LSB^2");
      }
    }

    // A full-scale noise-free tone gives SQNR 6.02 bits + 1.76 dB within 0.3 dB.
    void adc_sqnr() {
      Models models;
      for (const int bits : {10, 12, 14}) {
        Block block;
        block.samples = 1 << 16;
        block.build();
        const double full_scale = 0.01, step = full_scale / std::ldexp(1.0, bits - 1);
        const double amplitude = (std::ldexp(1.0, bits - 1) - 1) * step;
        const double cycles = (std::sqrt(5.0) - 1) / 8;  // incommensurate with the window
        std::vector<cfloat> x(block.count());
        for (std::size_t n = 0; n < x.size(); ++n) {
          const double angle = 2 * kPi * cycles * static_cast<double>(n);
          x[n] = {static_cast<float>(amplitude * std::cos(angle)),
                  static_cast<float>(amplitude * std::sin(angle))};
        }
        const Quantized q =
            quantize(models,
                     "{bits: " + std::to_string(bits) + ", full_scale_sqrt_w: 0.01}",
                     0,
                     block,
                     x);
        require(std::abs(q.step - step) <= 1e-15 * step, "step from full_scale_sqrt_w");
        double signal = 0, error = 0;
        for (std::size_t n = 0; n < x.size(); ++n) {
          const std::complex<double> in(x[n].real(), x[n].imag()),
              out(q.output[n].real(), q.output[n].imag());
          signal += std::norm(in);
          error += std::norm(out - in);
        }
        const double sqnr = 10 * std::log10(signal / error), expected = 6.02 * bits + 1.76;
        require(std::abs(sqnr - expected) <= 0.3,
                "bits " + std::to_string(bits) + " SQNR " + std::to_string(sqnr) + " dB");
      }
    }

    // With headroom_db = 6 the clipped fraction of each quadrature matches
    // Q((2^(b-1) - 0.5) step / s_q) + Q((2^(b-1) + 0.5) step / s_q) within 5 binomial sigma.
    // Rail counts per channel from the output codes match a host recount.
    void adc_clipping() {
      Models models;
      Block block;
      block.channels = 3;
      block.windows = 20;
      block.samples = 20000;
      block.build();
      const double deviation = 2.0e-4;
      const std::vector<cfloat> x = gaussian(block.count(), deviation, 47);
      const Quantized q =
          quantize(models, "{bits: 10, headroom_db: 6}", 2 * deviation * deviation, block, x);
      const double half = std::ldexp(1.0, q.bits - 1);
      require(std::abs(q.step - deviation * std::pow(10.0, 0.3) / half) <= 1e-15 * q.step,
              "step from headroom_db");
      const double p = q_function((half - 0.5) * q.step / deviation) +
                       q_function((half + 0.5) * q.step / deviation);
      const std::size_t per_channel = x.size() / static_cast<std::size_t>(block.channels);
      for (int part = 0; part < 2; ++part) {
        std::size_t clipped_total = 0;
        for (int ch = 0; ch < block.channels; ++ch) {
          std::size_t rails = 0, expected_rails = 0;
          for (std::size_t i = ch * per_channel; i < (ch + 1) * per_channel; ++i) {
            const float in = part ? x[i].imag() : x[i].real();
            const float out = part ? q.output[i].imag() : q.output[i].real();
            bool clipped = false;
            const double code = reference_code(in, q.step, q.bits, clipped);
            clipped_total += clipped;
            expected_rails += code == half - 1 || code == -half;
            const double got = std::nearbyint(static_cast<double>(out) / q.step);
            rails += got == half - 1 || got == -half;
          }
          require(rails == expected_rails,
                  "channel " + std::to_string(ch) + " rail count " + std::to_string(rails) +
                      " differs from " + std::to_string(expected_rails));
        }
        const double n = static_cast<double>(x.size());
        const double sigma = std::sqrt(n * p * (1 - p));
        require(std::abs(static_cast<double>(clipped_total) - n * p) <= 5 * sigma,
                std::string("clipped ") + (part ? "Q" : "I") + " components " +
                    std::to_string(clipped_total) + ", expected " + std::to_string(n * p));
      }
    }

    // The description and the ranging formulas, through gain and filter.
    void adc_ranging() {
      Models models;
      const double noise = 3.0e-10, s_q = std::sqrt(noise / 2);
      auto step_of = [&](const std::string& yaml, const SignalDescription& in) {
        return described(models.create(kAdc, yaml), in);
      };
      const SignalDescription in = description(Domain::fast_time, kFs, noise);
      auto close = [](double a, double b) { return std::abs(a - b) <= 1e-12 * std::abs(b); };
      // Defaults: 14 bits, 4 LSB: full scale / s_q = 2048 (66.2 dB).
      const SignalDescription defaults = step_of("{}", in);
      require(close(defaults.quantization_step, s_q / 4), "default step");
      require(close(std::ldexp(defaults.quantization_step, 13) / s_q, 2048), "default full scale");
      require(close(defaults.noise_power,
                    noise + defaults.quantization_step * defaults.quantization_step / 6),
              "noise power adds step^2 / 6");
      SignalDescription expected = in;
      expected.quantization_step = defaults.quantization_step;
      expected.noise_power = defaults.noise_power;
      require(same(expected, defaults), "nothing else changes");
      require(close(step_of("{noise_lsb: 2.5, bits: 12}", in).quantization_step, s_q / 2.5),
              "noise_lsb");
      require(close(step_of("{headroom_db: 20, bits: 12}", in).quantization_step, s_q * 10 / 2048),
              "headroom_db");
      require(step_of("{full_scale_sqrt_w: 0.5, bits: 8}", in).quantization_step == 0.5 / 128,
              "full_scale_sqrt_w");
      // Gain 2 before the ADC doubles the step.
      const SignalDescription gained =
          described(models.create("curf.simulation.receiver.gain", "{gain: 2}"), in);
      require(close(step_of("{}", gained).quantization_step, 2 * s_q / 4),
              "gain 2 doubles the step");
      // The filter's noise power gain sets the step after it.
      IReceiverEffect& f = models.create(kFilter, "{order: 7}");
      const SignalDescription filtered = described(f, in);
      const double gain = as_filter(f).design().power_gain;
      require(close(step_of("{}", filtered).quantization_step, std::sqrt(noise * gain / 2) / 4),
              "the step follows the filtered noise power");
    }

    // Refusals.
    void adc_refusals() {
      Models models;
      models.refuse(kAdc, "{bits: 1}", "bits");
      models.refuse(kAdc, "{bits: 25}", "bits");
      models.refuse(kAdc, "{noise_lsb: 4, headroom_db: 10}", "adc: set at most one");
      models.refuse(kAdc, "{noise_lsb: 4, full_scale_sqrt_w: 1}", "adc: set at most one");
      models.refuse(kAdc, "{headroom_db: 10, full_scale_sqrt_w: 1}", "adc: set at most one");
      models.refuse(kAdc, "{noise_lsb: 0}", "$.noise_lsb: value must be greater than the minimum");
      models.refuse(kAdc,
                    "{headroom_db: 0}",
                    "$.headroom_db: value must be greater than the minimum");
      models.refuse(kAdc,
                    "{full_scale_sqrt_w: 0}",
                    "$.full_scale_sqrt_w: value must be greater than the minimum");
      SignalDescription out{};
      for (const char* yaml : {"{}", "{noise_lsb: 3}", "{headroom_db: 12}"})
        refused(models.create(kAdc, yaml).describe(description(Domain::fast_time, kFs), out),
                "adc: automatic ranging needs receiver noise; set full_scale_sqrt_w",
                std::string(yaml) + " without noise");
      ok(models.create(kAdc, "{full_scale_sqrt_w: 1.0e-3}")
             .describe(description(Domain::fast_time, kFs), out));
      IReceiverEffect& effect = models.create(kAdc, "{}");
      SignalDescription quantized = description(Domain::fast_time, kFs, 1e-12);
      quantized.quantization_step = 1e-7;
      refused(effect.describe(quantized, out),
              "adc: the input is already quantized",
              "a second ADC");
      refused(effect.describe(description(Domain::fd_stepped, 0, 1e-12), out), "adc:", "adc in FD");
      ok(effect.describe(description(Domain::dechirped, kFs, 1e-12), out));
    }

    // The order rules in a chain hold whatever the chain order.
    void order_rules() {
      Models models;
      SignalDescription noisy =
          described(models.create("curf.simulation.receiver.thermal_noise",
                                  "{noise: {mode: hardware, temperature_k: 290}}"),
                    description(Domain::fast_time, kFs));
      SignalDescription out{};
      refused(models.create(kStc, "{range_m: 10}").describe(noisy, out), "stc:", "stc after noise");
      const SignalDescription quantized = described(models.create(kAdc, "{}"), noisy);
      refused(models.create(kFilter, "{}").describe(quantized, out),
              "filter:",
              "filter after the ADC");
      refused(models.create(kAdc, "{}").describe(quantized, out), "adc:", "two ADCs");
      // The fixed scenario order composes.
      SignalDescription chain =
          described(models.create(kStc, "{range_m: 100}"), description(Domain::fast_time, kFs));
      chain = described(models.create("curf.simulation.receiver.thermal_noise",
                                      "{noise: {mode: hardware, temperature_k: 290}}"),
                        chain);
      chain = described(models.create(kFilter, "{}"), chain);
      chain = described(models.create("curf.simulation.receiver.gain", "{gain: 3}"), chain);
      chain = described(models.create(kAdc, "{}"), chain);
      require(chain.quantization_step > 0 && chain.sample_rate_hz == kFs,
              "the fixed order composes");
    }

    // ---------------------------------------------------------------------------------------
    // Determinism and no host sync
    // ---------------------------------------------------------------------------------------

    struct Prepared {
      IReceiverEffect* effect;
      std::string name;
    };

    std::vector<Prepared> prepared_effects(Models& models) {
      std::vector<Prepared> effects;
      IReceiverEffect& s = models.create(kStc, "{range_m: 400}");
      described(s, description(Domain::fast_time, kFs));
      IReceiverEffect& f = models.create(kFilter, "{family: chebyshev1, order: 6}");
      described(f, description(Domain::fast_time, kFs, 1e-6));
      IReceiverEffect& a = models.create(kAdc, "{bits: 8}");
      described(a, description(Domain::fast_time, kFs, 1e-6));
      for (IReceiverEffect* effect : {&s, &f, &a}) models.prepare(*effect);
      return {{&s, "stc"}, {&f, "filter"}, {&a, "adc"}};
    }

    Block test_block(int windows, std::int64_t index) {
      Block block;
      block.channels = 2;
      block.windows = windows;
      block.samples = 1500;
      block.block_index = index;
      block.axis0 = 0.5e-6;
      block.since_tx_s.assign(static_cast<std::size_t>(windows), 0);
      block.build();
      return block;
    }

    // Two runs, and runs with different block splits, are bitwise identical.
    void determinism() {
      Models models;
      const std::vector<Prepared> effects = prepared_effects(models);
      const int windows = 6;
      Block whole = test_block(windows, 0);
      const std::vector<cfloat> x = gaussian(whole.count(), 1e-3, 3);
      for (const Prepared& entry : effects) {
        const std::vector<cfloat> first = apply(*entry.effect, whole, x);
        const std::vector<cfloat> second = apply(*entry.effect, whole, x);
        require(std::memcmp(first.data(), second.data(), first.size() * sizeof(cfloat)) == 0,
                entry.name + ": two runs differ");
        const std::vector<cfloat> in_place = apply(*entry.effect, whole, x, true);
        require(std::memcmp(first.data(), in_place.data(), first.size() * sizeof(cfloat)) == 0,
                entry.name + ": in-place output differs");
        // Split the windows into blocks of 1, 3 and 2 (each block's rows are contiguous per
        // channel).
        std::size_t begin = 0;
        std::int64_t index = 1;
        for (const int part : {1, 3, 2}) {
          Block block = test_block(part, index++);
          std::vector<cfloat> slice(block.count());
          for (int ch = 0; ch < 2; ++ch)
            for (int w = 0; w < part; ++w)
              std::copy_n(
                  x.begin() + static_cast<std::ptrdiff_t>((ch * windows + begin + w) * 1500),
                  1500,
                  slice.begin() + static_cast<std::ptrdiff_t>((ch * part + w) * 1500));
          const std::vector<cfloat> got = apply(*entry.effect, block, slice);
          for (int ch = 0; ch < 2; ++ch)
            for (int w = 0; w < part; ++w)
              require(std::memcmp(got.data() + (ch * part + w) * 1500,
                                  first.data() + (ch * windows + begin + w) * 1500,
                                  1500 * sizeof(cfloat)) == 0,
                      entry.name + ": block split changes the output");
          begin += static_cast<std::size_t>(part);
        }
      }
    }

    // Apply makes no host sync: a second call captures into a CUDA graph (global capture mode
    // refuses synchronizing calls) and the graph reproduces the direct output.
    void no_host_sync() {
      Models models;
      const std::vector<Prepared> effects = prepared_effects(models);
      Block block = test_block(4, 0);
      const std::vector<cfloat> x = gaussian(block.count(), 1e-3, 9);
      for (const Prepared& entry : effects) {
        const std::vector<cfloat> direct = apply(*entry.effect, block, x);
        const Stream stream = make_stream();
        block.upload_input(x);
        cuda_ok(cudaMemset(block.output.data, 0, block.count() * sizeof(cfloat)));
        cuda_ok(cudaDeviceSynchronize());
        SignalBlock out = block.output_block();
        cuda_ok(cudaStreamBeginCapture(stream.handle(), cudaStreamCaptureModeGlobal));
        const Status status =
            entry.effect->apply(block.pulse, block.signal, out, context(stream.handle()));
        cudaGraph_t graph = nullptr;
        const cudaError_t captured = cudaStreamEndCapture(stream.handle(), &graph);
        require(is_ok(status),
                entry.name + ": apply under capture: " + (status.message ? status.message : ""));
        require(captured == cudaSuccess,
                entry.name + ": end capture: " + cudaGetErrorString(captured));
        cudaGraphExec_t exec = nullptr;
        cuda_ok(cudaGraphInstantiate(&exec, graph, 0));
        cuda_ok(cudaGraphLaunch(exec, stream.handle()));
        ok(stream.synchronize());
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        const std::vector<cfloat> replay = block.download(block.output);
        require(std::memcmp(direct.data(), replay.data(), direct.size() * sizeof(cfloat)) == 0,
                entry.name + ": the captured graph differs from the direct call");
      }
    }

    // Call checks: identity and storage refusals before any work.
    void call_checks() {
      Models models;
      const std::vector<Prepared> effects = prepared_effects(models);
      for (const Prepared& entry : effects) {
        Block block = test_block(2, 0);
        const Stream stream = make_stream();
        SignalBlock out = block.output_block();
        PulseBlock other = block.pulse;
        other.header.run_id = kRunId + 1;
        refused(entry.effect->apply(other, block.signal, out, context(stream.handle())),
                "identity",
                entry.name + ": another run's block");
        SignalBlock overlapping = block.signal;
        overlapping.data.data = static_cast<char*>(block.signal.data.data) + 256;
        refused(
            entry.effect->apply(block.pulse, block.signal, overlapping, context(stream.handle())),
            "overlap",
            entry.name + ": overlapping output");
        refused(entry.effect->apply(block.pulse, block.signal, out, context(cudaStreamLegacy)),
                "explicit nondefault stream",
                entry.name + ": legacy stream");
      }
      Models fresh;
      IReceiverEffect& unprepared = fresh.create(kAdc, "{full_scale_sqrt_w: 1}");
      Block block = test_block(1, 0);
      const Stream stream = make_stream();
      SignalBlock out = block.output_block();
      refused(unprepared.apply(block.pulse, block.signal, out, context(stream.handle())),
              "not described",
              "an unprepared ADC");
    }

    const std::map<std::string, std::function<void()>>& checks() {
      static const std::map<std::string, std::function<void()>> table = {
          {"thermal_noise_bandwidth", thermal_noise_bandwidth},
          {"stc_gain", stc_gain},
          {"stc_order", stc_order},
          {"stc_receive_only", stc_receive_only},
          {"filter_scipy", filter_scipy},
          {"filter_response", filter_response},
          {"filter_convolution", filter_convolution},
          {"filter_chunks", filter_chunks},
          {"filter_workspace", filter_workspace},
          {"filter_delay", filter_delay},
          {"filter_noise", filter_noise},
          {"filter_bandwidth_check", filter_bandwidth_check},
          {"filter_refusals", filter_refusals},
          {"filter_dc", filter_dc},
          {"adc_codes", adc_codes},
          {"adc_error", adc_error},
          {"adc_sqnr", adc_sqnr},
          {"adc_clipping", adc_clipping},
          {"adc_ranging", adc_ranging},
          {"adc_refusals", adc_refusals},
          {"order_rules", order_rules},
          {"determinism", determinism},
          {"no_host_sync", no_host_sync},
          {"call_checks", call_checks}};
      return table;
    }
  }  // namespace
}  // namespace receiver_hw_test

int main(int argc, char** argv) {
  using namespace receiver_hw_test;
  const auto& table = checks();
  if (argc != 2 || !table.count(argv[1])) {
    std::fprintf(stderr, "usage: %s CHECK\nchecks:", argv[0]);
    for (const auto& entry : table) std::fprintf(stderr, " %s", entry.first.c_str());
    std::fprintf(stderr, "\n");
    return 2;
  }
  try {
    table.at(argv[1])();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL %s: %s\n", argv[1], error.what());
    return 1;
  }
  std::printf("PASS %s\n", argv[1]);
  return 0;
}
