// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The hull's wave sums on the GPU (seakeeping_waves.hpp): one block per few time
 * rows, each thread a fixed stride of the waves, then a fixed shared-memory tree reduction
 * per row.
 */
#include <algorithm>
#include <curf/core/constants.hpp>

#include "radio/seakeeping_waves.hpp"

namespace curf::scene::detail {
  namespace {
    constexpr int kThreadsPerBlock = 256;
    constexpr int kMaxChannels = 6;

    struct Complex {
      double re, im;
    };

    __device__ Complex multiply(Complex a, Complex b) {
      return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
    }

    __device__ Complex divide(Complex a, Complex b) {
      const double norm = b.re * b.re + b.im * b.im;
      return {(a.re * b.re + a.im * b.im) / norm, (a.im * b.re - a.re * b.im) / norm};
    }

    // The rule's mean of exp(i(a u + b v)) and its least-squares slopes in u and v. By the
    // rule's symmetry the mean is real and the slopes imaginary; the imaginary parts of the
    // slopes are returned.
    struct PlaneFit {
      double mean, slope_u, slope_v;
    };

    __device__ PlaneFit plane_fit(const WaterplaneRule& rule, double a, double b) {
      const double* length_nodes = rule.nodes;
      const double* length_weights = length_nodes + rule.length_count;
      const double* beam_nodes = length_weights + rule.length_count;
      const double* beam_weights = beam_nodes + rule.beam_count;
      PlaneFit fit{0.0, 0.0, 0.0};
      if (rule.shape == WaterplaneShape::rectangle) {
        double length_mean = 0.0, length_slope = 0.0, beam_mean = 0.0, beam_slope = 0.0;
        for (int n = 0; n < rule.length_count; ++n) {
          double sine = 0.0, cosine = 0.0;
          sincos(a * length_nodes[n], &sine, &cosine);
          length_mean += length_weights[n] * cosine;
          length_slope += length_weights[n] * length_nodes[n] * sine;
        }
        for (int m = 0; m < rule.beam_count; ++m) {
          double sine = 0.0, cosine = 0.0;
          sincos(b * beam_nodes[m], &sine, &cosine);
          beam_mean += beam_weights[m] * cosine;
          beam_slope += beam_weights[m] * beam_nodes[m] * sine;
        }
        fit.mean = length_mean * beam_mean;
        fit.slope_u = length_slope / rule.length_second_moment * beam_mean;
        fit.slope_v = beam_slope / rule.beam_second_moment * length_mean;
        return fit;
      }
      for (int n = 0; n < rule.length_count; ++n) {
        const double u = length_nodes[n];
        const double half_chord = sqrt(1.0 - u * u);
        double sine_u = 0.0, cosine_u = 0.0;
        sincos(a * u, &sine_u, &cosine_u);
        for (int m = 0; m < rule.beam_count; ++m) {
          const double v = half_chord * beam_nodes[m];
          const double weight = length_weights[n] * beam_weights[m] * half_chord;
          double sine_v = 0.0, cosine_v = 0.0;
          sincos(b * v, &sine_v, &cosine_v);
          fit.mean += weight * cosine_u * cosine_v;
          fit.slope_u += weight * u * sine_u * cosine_v;
          fit.slope_v += weight * v * cosine_u * sine_v;
        }
      }
      fit.mean /= rule.weight_sum;
      fit.slope_u /= rule.weight_sum * rule.length_second_moment;
      fit.slope_v /= rule.weight_sum * rule.beam_second_moment;
      return fit;
    }

    // Linear interpolation position on an increasing axis, held at the ends.
    __device__ void bracket(const double* axis, int count, double x, int& lower, double& fraction) {
      lower = 0;
      fraction = 0.0;
      if (count < 2 || !(x > axis[0])) return;
      if (!(x < axis[count - 1])) {
        lower = count - 2;
        fraction = 1.0;
        return;
      }
      int upper = count - 1;
      while (upper - lower > 1) {
        const int middle = (lower + upper) / 2;
        if (axis[middle] <= x)
          lower = middle;
        else
          upper = middle;
      }
      fraction = (x - axis[lower]) / (axis[lower + 1] - axis[lower]);
    }

    // The periodic heading bracket: x wrapped into [axis[0], axis[0] + 360); past the last
    // node it interpolates toward the first node plus 360.
    __device__ void heading_bracket(const double* axis,
                                    int count,
                                    double x,
                                    int& lower,
                                    int& upper,
                                    double& fraction) {
      double wrapped = x - 360.0 * floor((x - axis[0]) / 360.0);
      if (wrapped >= axis[0] + 360.0) wrapped -= 360.0;
      lower = 0;
      upper = 0;
      fraction = 0.0;
      if (count < 2) return;
      if (wrapped >= axis[count - 1]) {
        lower = count - 1;
        upper = 0;
        fraction = (wrapped - axis[count - 1]) / (axis[0] + 360.0 - axis[count - 1]);
        return;
      }
      int high = count - 1;
      while (high - lower > 1) {
        const int middle = (lower + high) / 2;
        if (axis[middle] <= wrapped)
          lower = middle;
        else
          high = middle;
      }
      upper = lower + 1;
      fraction = (wrapped - axis[lower]) / (axis[upper] - axis[lower]);
    }

    // The complex RAO and its rate along the track. At a cell boundary, take the
    // slope in the direction of motion. Above the highest frequency both are zero.
    __device__ Complex rao_value(const RaoTableView& table,
                                 int dof,
                                 double omega_rad_s,
                                 double heading_deg,
                                 double speed_mps,
                                 double heading_rate_deg_s,
                                 double speed_rate_m_s2,
                                 Complex* rate) {
      if (rate) *rate = {};
      if (omega_rad_s > table.frequency_rad_s[table.frequency_count - 1]) return {0.0, 0.0};
      int frequency = 0, heading_low = 0, heading_high = 0, speed = 0;
      double frequency_fraction = 0.0, heading_fraction = 0.0, speed_fraction = 0.0;
      bracket(table.frequency_rad_s,
              table.frequency_count,
              omega_rad_s,
              frequency,
              frequency_fraction);
      heading_bracket(table.heading_deg,
                      table.heading_count,
                      heading_deg,
                      heading_low,
                      heading_high,
                      heading_fraction);
      bracket(table.speed_mps, table.speed_count, speed_mps, speed, speed_fraction);
      double heading_fraction_rate = 0.0, speed_fraction_rate = 0.0;
      if (rate && table.heading_count > 1 && heading_rate_deg_s != 0.0) {
        if (heading_fraction == 0.0 && heading_rate_deg_s < 0.0) {
          heading_high = heading_low;
          heading_low = heading_low == 0 ? table.heading_count - 1 : heading_low - 1;
          heading_fraction = 1.0;
        }
        const double high_deg = table.heading_deg[heading_high] + (heading_high == 0 ? 360.0 : 0.0);
        heading_fraction_rate = heading_rate_deg_s / (high_deg - table.heading_deg[heading_low]);
      }
      if (rate && table.speed_count > 1 && speed_rate_m_s2 != 0.0) {
        const double first_speed = table.speed_mps[0];
        const double last_speed = table.speed_mps[table.speed_count - 1];
        if ((speed_mps > first_speed || (speed_mps == first_speed && speed_rate_m_s2 > 0.0)) &&
            (speed_mps < last_speed || (speed_mps == last_speed && speed_rate_m_s2 < 0.0))) {
          if (speed_fraction == 0.0 && speed_rate_m_s2 < 0.0 && speed > 0) {
            --speed;
            speed_fraction = 1.0;
          }
          speed_fraction_rate =
              speed_rate_m_s2 / (table.speed_mps[speed + 1] - table.speed_mps[speed]);
        }
      }
      const int frequency_high = table.frequency_count > 1 ? frequency + 1 : frequency;
      const int speed_high = table.speed_count > 1 ? speed + 1 : speed;
      Complex sum{0.0, 0.0};
      for (int corner = 0; corner < 8; ++corner) {
        const bool high_f = corner & 1, high_h = corner & 2, high_s = corner & 4;
        const double fw = high_f ? frequency_fraction : 1.0 - frequency_fraction;
        const double hw = high_h ? heading_fraction : 1.0 - heading_fraction;
        const double sw = high_s ? speed_fraction : 1.0 - speed_fraction;
        const double weight = fw * hw * sw;
        const double weight_rate =
            fw * ((high_h ? heading_fraction_rate : -heading_fraction_rate) * sw +
                  hw * (high_s ? speed_fraction_rate : -speed_fraction_rate));
        if (weight == 0.0 && weight_rate == 0.0) continue;
        const std::int64_t index =
            ((static_cast<std::int64_t>(dof) * table.speed_count + (high_s ? speed_high : speed)) *
                 table.heading_count +
             (high_h ? heading_high : heading_low)) *
                table.frequency_count +
            (high_f ? frequency_high : frequency);
        if (weight != 0.0) {
          sum.re += weight * table.values[2 * index];
          sum.im += weight * table.values[2 * index + 1];
        }
        if (weight_rate != 0.0) {
          rate->re += weight_rate * table.values[2 * index];
          rate->im += weight_rate * table.values[2 * index + 1];
        }
      }
      return sum;
    }

    // The channel coefficients A of one wave at one row.
    __device__ void coefficients(HullResponse response,
                                 const SeaWave& wave,
                                 const HullRow& row,
                                 double encounter_rad_s,
                                 const WaterplaneRule& rule,
                                 const HullModes& modes,
                                 const RaoTableView& table,
                                 Complex (&out)[kMaxChannels],
                                 Complex* rates = nullptr) {
      const double along_rad_m =
          wave.k_rad_m[0] * row.heading[0] + wave.k_rad_m[1] * row.heading[1];
      const double across_rad_m =
          -wave.k_rad_m[0] * row.heading[1] + wave.k_rad_m[1] * row.heading[0];
      if (response == HullResponse::rao) {
        double relative_deg = atan2(across_rad_m, along_rad_m) * (180.0 / kPi);
        if (relative_deg < 0.0) relative_deg += 360.0;
        const double speed_mps = hypot(row.velocity_mps[0], row.velocity_mps[1]);
        for (int dof = 0; dof < 6; ++dof)
          out[dof] = rao_value(table,
                               dof,
                               wave.omega_rad_s,
                               relative_deg,
                               speed_mps,
                               -row.heading_rate_deg_s,
                               row.speed_rate_m_s2,
                               rates ? rates + dof : nullptr);
        return;
      }

      const PlaneFit fit =
          plane_fit(rule, along_rad_m * rule.half_length_m, across_rad_m * rule.half_beam_m);
      const double smith_heave = exp(-wave.k_abs_rad_m * rule.draft_m);
      const double smith_slope = exp(-0.5 * wave.k_abs_rad_m * rule.draft_m);
      out[0] = {fit.mean * smith_heave, 0.0};
      out[1] = {0.0, fit.slope_v / rule.half_beam_m * smith_slope};
      out[2] = {0.0, -fit.slope_u / rule.half_length_m * smith_slope};
      if (response == HullResponse::steady) {
        for (int mode = 0; mode < 3; ++mode) {
          const double omega = modes.omega_rad_s[mode];
          const double damping_term = 2.0 * modes.damping[mode] * omega * encounter_rad_s;
          const double encounter_squared = encounter_rad_s * encounter_rad_s;
          const Complex denominator{omega * omega - encounter_squared, -damping_term};
          const Complex numerator =
              mode == 0 ? Complex{omega * omega - modes.added_mass_fraction * encounter_squared,
                                  -damping_term}
                        : Complex{omega * omega, 0.0};
          out[mode] = multiply(divide(numerator, denominator), out[mode]);
        }
      }
    }

    // The coefficients of every wave at one row, for a course that does not change.
    __global__ void wave_coefficients_kernel(HullResponse response,
                                             const SeaWave* waves,
                                             std::int64_t wave_count,
                                             const HullRow* rows,
                                             WaterplaneRule rule,
                                             HullModes modes,
                                             RaoTableView table,
                                             double* coefficients_out) {
      const HullRow row = rows[0];
      const int channels = response_channels(response);
      for (std::int64_t j = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           j < wave_count;
           j += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const SeaWave wave = waves[j];
        const double encounter_rad_s = wave.omega_rad_s - (row.velocity_mps[0] * wave.k_rad_m[0] +
                                                           row.velocity_mps[1] * wave.k_rad_m[1]);
        Complex coefficient[kMaxChannels];
        coefficients(response, wave, row, encounter_rad_s, rule, modes, table, coefficient);
        for (int channel = 0; channel < channels; ++channel) {
          coefficients_out[2 * (j * channels + channel)] = coefficient[channel].re;
          coefficients_out[2 * (j * channels + channel) + 1] = coefficient[channel].im;
        }
      }
    }

    // The sums of one block of Rows time rows (the last block may hold fewer): each thread
    // reads a wave once and adds its term to every row, so the waves stream from memory once
    // per block instead of once per row. Each row keeps its own per-thread sums over the same
    // waves in the same order and the same tree reduction, so its result does not depend on
    // the rows it shares a block with. Fixed reads the coefficients A of a wave once from
    // fixed_coefficients; otherwise they are computed at every row.
    template <int Channels, int Rows, bool Fixed>
    __device__ __forceinline__ void hull_sums(HullResponse response,
                                              const SeaWave* waves,
                                              std::int64_t wave_count,
                                              const HullRow* rows,
                                              std::int64_t row_count,
                                              WaterplaneRule rule,
                                              HullModes modes,
                                              RaoTableView table,
                                              const double* fixed_coefficients,
                                              double nyquist_rad_s,
                                              double* out) {
      __shared__ double partial[2 * Channels][kThreadsPerBlock];
      __shared__ HullRow block[Rows];
      const std::int64_t first_row = static_cast<std::int64_t>(blockIdx.x) * Rows;
      const int block_rows =
          row_count - first_row < Rows ? static_cast<int>(row_count - first_row) : Rows;
      if (static_cast<int>(threadIdx.x) < block_rows)
        block[threadIdx.x] = rows[first_row + threadIdx.x];
      __syncthreads();
      double sums[Rows][2 * Channels] = {};
      for (std::int64_t j = threadIdx.x; j < wave_count; j += kThreadsPerBlock) {
        const SeaWave wave = waves[j];
        Complex coefficient[kMaxChannels];
        if constexpr (Fixed)
          for (int channel = 0; channel < Channels; ++channel)
            coefficient[channel] = {fixed_coefficients[2 * (j * Channels + channel)],
                                    fixed_coefficients[2 * (j * Channels + channel) + 1]};
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          if (r >= block_rows) break;
          const HullRow& row = block[r];
          const double encounter_rad_s = wave.omega_rad_s - (row.velocity_mps[0] * wave.k_rad_m[0] +
                                                             row.velocity_mps[1] * wave.k_rad_m[1]);
          // The table cannot hold an encounter frequency above its Nyquist frequency.
          if (!(fabs(encounter_rad_s) <= nyquist_rad_s)) continue;
          const double phase_rad = wave.k_rad_m[0] * row.center_m[0] +
                                   wave.k_rad_m[1] * row.center_m[1] -
                                   wave.omega_rad_s * row.time_s;
          double sine = 0.0, cosine = 0.0;
          sincos(phase_rad, &sine, &cosine);
          const Complex factor =
              multiply({wave.amplitude_m[0], wave.amplitude_m[1]}, {cosine, sine});
          Complex coefficient_rates[kMaxChannels];
          if constexpr (!Fixed)
            coefficients(response,
                         wave,
                         row,
                         encounter_rad_s,
                         rule,
                         modes,
                         table,
                         coefficient,
                         Channels == 6 ? coefficient_rates : nullptr);
          for (int channel = 0; channel < Channels; ++channel) {
            const Complex term = multiply(coefficient[channel], factor);
            sums[r][channel] += term.re;
            sums[r][Channels + channel] += encounter_rad_s * term.im;  // Re(-i w_e term)
            if constexpr (!Fixed && Channels == 6)
              sums[r][Channels + channel] += multiply(coefficient_rates[channel], factor).re;
          }
        }
      }
      for (int r = 0; r < Rows; ++r) {
        if (r >= block_rows) break;
        __syncthreads();  // the previous row's tree has been read
        for (int channel = 0; channel < 2 * Channels; ++channel)
          partial[channel][threadIdx.x] = sums[r][channel];
        __syncthreads();
        for (int width = kThreadsPerBlock / 2; width > 0; width /= 2) {
          if (static_cast<int>(threadIdx.x) < width)
            for (int channel = 0; channel < 2 * Channels; ++channel)
              partial[channel][threadIdx.x] += partial[channel][threadIdx.x + width];
          __syncthreads();
        }
        if (static_cast<int>(threadIdx.x) < 2 * Channels)
          out[(first_row + r) * 2 * Channels + threadIdx.x] = partial[threadIdx.x][0];
      }
    }

    // Fixed coefficients: a block shares each wave's load across Rows rows.
    template <int Channels, int Rows>
    __global__ void fixed_response_kernel(HullResponse response,
                                          const SeaWave* waves,
                                          std::int64_t wave_count,
                                          const HullRow* rows,
                                          std::int64_t row_count,
                                          WaterplaneRule rule,
                                          HullModes modes,
                                          RaoTableView table,
                                          const double* fixed_coefficients,
                                          double nyquist_rad_s,
                                          double* out) {
      hull_sums<Channels, Rows, true>(response,
                                      waves,
                                      wave_count,
                                      rows,
                                      row_count,
                                      rule,
                                      modes,
                                      table,
                                      fixed_coefficients,
                                      nyquist_rad_s,
                                      out);
    }

    // Coefficients at every row: their cost dominates, so sharing the waves gains nothing
    // while more rows per block cost registers and local memory (about 1.4x slower at 2 to 8
    // rows on a turning course). One row per block, and three blocks per multiprocessor
    // (at most 80 registers) hide the latency of the coefficients better than two.
    template <int Channels>
    __global__ void __launch_bounds__(kThreadsPerBlock, 3)
        row_response_kernel(HullResponse response,
                            const SeaWave* waves,
                            std::int64_t wave_count,
                            const HullRow* rows,
                            std::int64_t row_count,
                            WaterplaneRule rule,
                            HullModes modes,
                            RaoTableView table,
                            const double* fixed_coefficients,
                            double nyquist_rad_s,
                            double* out) {
      hull_sums<Channels, 1, false>(response,
                                    waves,
                                    wave_count,
                                    rows,
                                    row_count,
                                    rule,
                                    modes,
                                    table,
                                    fixed_coefficients,
                                    nyquist_rad_s,
                                    out);
    }

    // With fixed coefficients one block per 8 rows (4 for rao, whose per-row sums take twice
    // the registers), otherwise one block per row.
    template <int Channels>
    void launch_rows(HullResponse response,
                     const SeaWave* waves,
                     std::int64_t wave_count,
                     const HullRow* rows,
                     std::int64_t row_count,
                     const WaterplaneRule& rule,
                     const HullModes& modes,
                     const RaoTableView& table,
                     const double* fixed_coefficients,
                     double nyquist_rad_s,
                     double* out,
                     cudaStream_t stream) {
      if (fixed_coefficients != nullptr) {
        constexpr int kRows = Channels == 6 ? 4 : 8;
        const std::int64_t blocks = (row_count + kRows - 1) / kRows;
        fixed_response_kernel<Channels, kRows>
            <<<static_cast<unsigned int>(blocks), kThreadsPerBlock, 0, stream>>>(response,
                                                                                 waves,
                                                                                 wave_count,
                                                                                 rows,
                                                                                 row_count,
                                                                                 rule,
                                                                                 modes,
                                                                                 table,
                                                                                 fixed_coefficients,
                                                                                 nyquist_rad_s,
                                                                                 out);
      } else {
        row_response_kernel<Channels>
            <<<static_cast<unsigned int>(row_count), kThreadsPerBlock, 0, stream>>>(
                response,
                waves,
                wave_count,
                rows,
                row_count,
                rule,
                modes,
                table,
                fixed_coefficients,
                nyquist_rad_s,
                out);
      }
    }
  }  // namespace

  Status launch_hull_response(HullResponse response,
                              const SeaWave* waves,
                              std::int64_t wave_count,
                              const HullRow* rows,
                              std::int64_t row_count,
                              const WaterplaneRule& rule,
                              const HullModes& modes,
                              const RaoTableView& table,
                              double nyquist_rad_s,
                              double* fixed_coefficients,
                              double* out,
                              cudaStream_t stream) noexcept {
    if (row_count < 0 || row_count > 0x7fffffff)
      return failure(StatusCode::invalid_argument, "seakeeping time grid exceeds one launch");
    if (row_count == 0) return success();
    if (fixed_coefficients != nullptr && wave_count > 0) {
      const std::int64_t blocks =
          std::min<std::int64_t>((wave_count + kThreadsPerBlock - 1) / kThreadsPerBlock, 65535);
      wave_coefficients_kernel<<<static_cast<unsigned int>(blocks), kThreadsPerBlock, 0, stream>>>(
          response,
          waves,
          wave_count,
          rows,
          rule,
          modes,
          table,
          fixed_coefficients);
    }
    if (response_channels(response) == 6)
      launch_rows<6>(response,
                     waves,
                     wave_count,
                     rows,
                     row_count,
                     rule,
                     modes,
                     table,
                     fixed_coefficients,
                     nyquist_rad_s,
                     out,
                     stream);
    else
      launch_rows<3>(response,
                     waves,
                     wave_count,
                     rows,
                     row_count,
                     rule,
                     modes,
                     table,
                     fixed_coefficients,
                     nyquist_rad_s,
                     out,
                     stream);
    return cuda_status(cudaGetLastError());
  }

}  // namespace curf::scene::detail
