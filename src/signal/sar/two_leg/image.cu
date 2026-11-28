// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <curf/coordinates/relationships.hpp>
#include <sar/two_leg/image.hpp>
#include <type_traits>

#include "backprojection.cuh"
#include "formation.cuh"
namespace curf::scene::detail {
  namespace {
    // Read one row of an f64[P, 3] position array.
    __device__ DVec geometry(const double* data, int row) {
      const std::size_t offset = std::size_t(row) * 3;
      return {data[offset], data[offset + 1], data[offset + 2]};
    }

    // Matched back-projection into image c64[ny, nx], one thread per pixel:
    //   I = sum_p,k a[p] b[k] conj(w[k]) Z[p,k] exp(-i2pi*Phi(fRF)) exp(+i2pi*fRF*d) / D
    // with d = (Rtx(pixel) + Rrx(pixel) - Rtx(SRP) - Rrx(SRP))/c. history Z is
    // c64[P, N]; tx, rx and srp are f64[P, 3] rebased to pixel (0, 0); a and b
    // are the pulse and frequency weights; matched w is c64[N] W/Tref; Phi is
    // the source TX/RX clock phase. Receiver residual phase stays in Z. state is
    // f64[4, ny, nx]: the real sum and carry, then the imaginary sum and carry.
    __global__ void refocus_kernel(const c64* history,
                                   const double* tx,
                                   const double* rx,
                                   const double* srp,
                                   const double* frequency_weights,
                                   const double* pulse_weights,
                                   const c64* matched,
                                   ImageGrid grid,
                                   c64* image,
                                   double* state) {
      const std::size_t pixels = static_cast<std::size_t>(grid.nx) * grid.ny;
      for (std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; index < pixels;
           index += std::size_t(blockDim.x) * gridDim.x) {
        const int ix = static_cast<int>(index % grid.nx);
        const int iy = static_cast<int>(index / grid.nx);
        const DVec point{
            grid.x_direction.x * (ix * grid.dx_m) + grid.y_direction.x * (iy * grid.dy_m),
            grid.x_direction.y * (ix * grid.dx_m) + grid.y_direction.y * (iy * grid.dy_m),
            grid.x_direction.z * (ix * grid.dx_m) + grid.y_direction.z * (iy * grid.dy_m)};

        // Compensated sums in a fixed [pulse, frequency] order, continued from
        // the earlier blocks' state, so a block adds only its own pulses.
        double sum_real = state[index], carry_real = state[pixels + index],
               sum_imag = state[2 * pixels + index], carry_imag = state[3 * pixels + index];
        for (int pulse = grid.first_pulse; pulse < grid.contributing_pulses; ++pulse) {
          const DVec reference = geometry(srp, pulse);
          const double delay_s = backprojection::differential_path(geometry(tx, pulse),
                                                                   geometry(rx, pulse),
                                                                   point,
                                                                   reference) /
                                 kSpeedOfLight;
          for (int k = 0; k < grid.frequency_count; ++k) {
            const double frequency_hz = grid.first_rf_hz + static_cast<double>(k) * grid.rf_step_hz;
            const c128 phase = phase_value(reduced_product(frequency_hz, delay_s));
            const c64 sample = history[static_cast<std::size_t>(pulse) * grid.frequency_count + k];
            const double weight = pulse_weights[pulse] * frequency_weights[k];
            const c128 corrected = backprojection::correct_history_sample(sample,
                                                                          matched[k],
                                                                          grid.clock,
                                                                          frequency_hz);
            const double corrected_real = corrected.real(), corrected_imag = corrected.imag();
            compensated(weight * (corrected_real * phase.real() - corrected_imag * phase.imag()),
                        sum_real,
                        carry_real);
            compensated(weight * (corrected_real * phase.imag() + corrected_imag * phase.real()),
                        sum_imag,
                        carry_imag);
          }
        }
        state[index] = sum_real;
        state[pixels + index] = carry_real;
        state[2 * pixels + index] = sum_imag;
        state[3 * pixels + index] = carry_imag;
        image[index] = {static_cast<float>(sum_real * grid.scale),
                        static_cast<float>(sum_imag * grid.scale)};
      }
    }

  }  // namespace
  Status refocus(unsigned blocks,
                 cudaStream_t stream,
                 const c64* history,
                 const double* tx,
                 const double* rx,
                 const double* srp,
                 const double* frequency_weights,
                 const double* pulse_weights,
                 const c64* matched,
                 ImageGrid grid,
                 c64* image,
                 double* state) noexcept {
    refocus_kernel<<<blocks, 128, 0, stream>>>(history,
                                               tx,
                                               rx,
                                               srp,
                                               frequency_weights,
                                               pulse_weights,
                                               matched,
                                               grid,
                                               image,
                                               state);
    return launch_status();
  }
  namespace backprojection {
    namespace {
      struct SimulatorRows {
        const c64* profile;
        const double *transmitters, *receivers, *references;
        c128* accumulator;
        c64* image;
        int bins, first_pulse;
        double scale;

        __device__ DVec tx(int row, DVec) const {
          return geometry(transmitters, first_pulse + row);
        }
        __device__ DVec rx(int row, DVec) const { return geometry(receivers, first_pulse + row); }
        __device__ DVec reference(int row, DVec) const {
          return geometry(references, first_pulse + row);
        }

        __device__ double anchor_bin(double path_m, FormationGrid grid) const {
          return (path_m / kSpeedOfLight) * grid.samples_per_second + grid.bins / 2;
        }

        __device__ c128 interpolate(int row, double sample) const {
          const double floor_sample = floor(sample);
          const double weight = sample - floor_sample;
          const std::size_t offset =
              static_cast<std::size_t>(row) * bins + static_cast<std::size_t>(floor_sample);
          const c64 low = profile[offset], high = profile[offset + 1];
          return {low.real() + weight * (high.real() - low.real()),
                  low.imag() + weight * (high.imag() - low.imag())};
        }

        __device__ void write(int x, int y, int nx, c128 sum) const {
          const std::size_t index = static_cast<std::size_t>(y) * nx + x;
          const c128 total{accumulator[index].real() + sum.real(),
                           accumulator[index].imag() + sum.imag()};
          accumulator[index] = total;
          image[index] = {static_cast<float>(total.real() * scale),
                          static_cast<float>(total.imag() * scale)};
        }
      };
    }  // namespace

    cudaError_t submit_prepared(cudaStream_t stream,
                                FormationGrid grid,
                                const PreparedProfiles& profiles) noexcept {
      std::visit(
          [&](const auto& input) {
            if constexpr (std::is_same_v<std::decay_t<decltype(input)>, SimulatorProfiles>) {
              const SimulatorRows rows{input.profiles,
                                       input.transmitters,
                                       input.receivers,
                                       input.references,
                                       input.accumulator,
                                       input.image,
                                       grid.bins,
                                       input.first_pulse,
                                       input.scale};
              launch_anchored(stream, rows, grid);
            } else {
              launch_checked(stream, grid, input);
            }
          },
          profiles);
      return cudaGetLastError();
    }

    Status compress_range_profiles(cudaStream_t stream,
                                   const c64* history,
                                   const double* pulse_weights,
                                   const double* frequency_weights,
                                   const c64* matched,
                                   PhaseClock clock,
                                   double first_rf_hz,
                                   double rf_step_hz,
                                   Grid grid,
                                   int batch,
                                   c128* spectrum,
                                   c64* profile,
                                   void* plan,
                                   RangeInverse inverse) noexcept {
      if (!inverse) return invalid("SAR range compression requires an inverse transform");
      Status status = success();
      const bool submitted = curf::detail::submit_range_compression(
          {grid.frequency_count, grid.fft_length},
          curf::detail::CompressionOrigin::integer_bin,
          grid.pulse_count,
          batch,
          spectrum,
          false,
          stream,
          SimulatorRangeHistory{history,
                                pulse_weights,
                                frequency_weights,
                                matched,
                                clock,
                                first_rf_hz,
                                rf_step_hz,
                                grid.first_pulse,
                                grid.frequency_count},
          SimulatorRangeProfiles{profile, grid.fft_length},
          [] { return true; },
          [&] {
            status = inverse(plan, spectrum);
            return is_ok(status);
          },
          [&] {
            status = launch_status();
            return is_ok(status);
          });
      return !submitted && is_ok(status) ? invalid("Invalid SAR range compression layout") : status;
    }

    Status backproject_anchored(cudaStream_t stream,
                                const c64* profile,
                                const double* tx,
                                const double* rx,
                                const double* srp,
                                Grid grid,
                                c128* accumulator,
                                c64* image) noexcept {
      const FormationGrid formation{grid.x_direction,
                                    grid.y_direction,
                                    {},
                                    grid.dx_m,
                                    grid.dy_m,
                                    grid.nx,
                                    grid.ny,
                                    grid.fft_length,
                                    grid.pulse_count,
                                    grid.center_rf_hz,
                                    grid.samples_per_second};
      const SimulatorProfiles
          profiles{profile, tx, rx, srp, accumulator, image, grid.first_pulse, grid.scale};
      return cuda_status(submit_prepared(stream, formation, profiles));
    }
  }  // namespace backprojection
  // Load the kernel with a zero-pixel launch during setup; the grid-stride loop
  // runs no iterations, so the null pointers are never touched.
  Status warm_sar_kernel(cudaStream_t stream) noexcept {
    refocus_kernel<<<1, 1, 0, stream>>>(nullptr,
                                        nullptr,
                                        nullptr,
                                        nullptr,
                                        nullptr,
                                        nullptr,
                                        nullptr,
                                        ImageGrid{},
                                        nullptr,
                                        nullptr);
    Status status = launch_status();
    if (!is_ok(status)) return status;
    // Zero rows and pixels: every grid-stride and pulse loop is empty.
    curf::detail::pack_range_history<<<1, 1, 0, stream>>>(static_cast<c128*>(nullptr),
                                                          {0, 0},
                                                          0,
                                                          0,
                                                          backprojection::SimulatorRangeHistory{});
    status = launch_status();
    if (!is_ok(status)) return status;
    curf::detail::center_range_profiles<<<1, 1, 0, stream>>>(
        static_cast<const c128*>(nullptr),
        {0, 0},
        0,
        backprojection::SimulatorRangeProfiles{});

    status = launch_status();
    if (!is_ok(status)) return status;
    return cuda_status(
        backprojection::submit_prepared(stream, {}, backprojection::SimulatorProfiles{}));
  }

}  // namespace curf::scene::detail
