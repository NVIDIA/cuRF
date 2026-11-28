// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Source PGA mathematics extracted from operators/sar/autofocus_op/autofocus_stage.hpp.
// This private CUDA-only stage preserves selection, full-length LUE integration and acceptance.
// Standalone packing, selective outputs and resources are provided by autofocus.cu.
//
// Algorithm (OPERATOR_API.md → AutofocusOp), on a (batch, n_range,
// n_az) working cube whose last axis is the declared azimuth:
//   1. Brightest scatterer per range bin; keep the brightest
//      min_scatterers whose peak power is 10× the bin mean. Extra
//      rows that pass the gate are clutter on a long azimuth axis
//      and would average the LUE to zero.
//   2. Circularly shift each selected scatterer to azimuth index 0
//      (so the LUE sees a small phase step, not a π checkerboard).
//   3. Rectangular window of the current width about index 0.
//   4. FFT the windowed n_az line -- zeros outside the window
//      included -- and LUE + integrate on all n_az bins, with the
//      occupied-energy skip. The window narrows the *image* support;
//      it must not narrow the transform. Packing the window to
//      `width` and FFTing that instead decimates the phase history
//      by n_az/width, so each LUE difference spans that many bins
//      and the estimator's small-angle form saturates -- which is
//      narrow-window edge loss.
//   5. Integrate, drop linear + constant (unobservable), apply the
//      conjugate to the full (unwindowed) image. Keep the candidate
//      only when image sharpness does not fall — later geometric
//      window shrinks otherwise overfit and defocus. First width is
//      window_fraction × n_az; subsequent widths halve.
//   6. Accumulate accepted per-iteration corrections. The in-image
//      apply uses that accumulator in the azimuth-FFT domain. The
//      emitted phase is the estimated error with the source reversal/half-shift.
//      Physical pulse mapping requires an independently qualified sampling relationship;
//      equal image and pulse lengths do not establish identity.
//
// A failed estimate (too few scatterers, or peak-to-peak above
// max_correction) copies the input image through, writes a zero
// phase, and fills sharpness from the uncorrected image.

#ifndef CURF_SRC_DETAIL_AUTOFOCUS_MATH_HPP_
#define CURF_SRC_DETAIL_AUTOFOCUS_MATH_HPP_

#include <cuda_runtime.h>
#include <matx.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda/std/complex>
#include <cuda/std/limits>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/processing/fft.hpp"
#include "common/processing/matx_memory.hpp"
#include "curf/signal/autofocus.h"

namespace curf::detail::pga {

  // Peak-to-mean power ratio that counts as "above local background".
  inline constexpr double kPgaMinPeakToMean = 10.0;
  // Fraction of azimuth-FFT energy that defines the occupied
  // low-frequency support. If that support is already most of n_az,
  // use every bin so a 1-sample-per-pulse helper is unchanged.
  inline constexpr double kPgaOccupiedEnergy = 0.99;
  inline constexpr double kPgaAllBinsFrac = 0.85;

  // Match source azimuth naming internally; the public API uses explicit axis 0 or 1.
  enum class AutofocusAzimuthAxis { kUnspecified, kU, kV };
  enum class AutofocusTermination : int32_t {
    kConverged = 0,
    kBudgetExhausted = 1,
    kRefusedSharpness = 2,
    kRefusedScatterers = 3,
    kRefusedMaxCorrection = 4,
    kStoppedScatterers = 5
  };

  /// @brief Preserve native CUDA failure details at the outer operation boundary.
  inline void check_cuda(const char*, const std::string&) { cuda_check(cudaGetLastError()); }

  struct AutofocusConfig {
    AutofocusAzimuthAxis azimuth_axis{AutofocusAzimuthAxis::kUnspecified};
    int64_t num_iterations{8};
    double window_fraction{0.5};
    int64_t min_scatterers{16};
    double max_correction{std::numeric_limits<double>::infinity()};
  };

  // What the run did, for the `termination` and `iterations` ports. Host-side
  // because every branch that decides it is already a host-side decision taken
  // after a device-to-host sync, so there is nothing to bring back.
  //
  // `iterations_accepted` is the number whose phase is in `phase_correction`,
  // which is not the number attempted: the loop applies an iteration, scores it,
  // and discards it if sharpness fell, so the last attempt is routinely not in
  // the estimate.
  struct AutofocusOutcome {
    AutofocusTermination termination{AutofocusTermination::kConverged};
    int64_t iterations_accepted{0};
  };

  template <typename T>
  struct AutofocusState {
    cuda::std::complex<T>* work{nullptr};
    cuda::std::complex<T>* candidate{nullptr};
    int32_t* peaks{nullptr};
    uint8_t* strong{nullptr};
    T* peak_pwr{nullptr};
    T* grad{nullptr};
    T* bin_pwr{nullptr};
    T* phase_iter{nullptr};
    T* phase_acc{nullptr};
    int32_t* counts{nullptr};
    T* p2p{nullptr};
    // Sharpness is accumulated and compared in double even when `T` is float:
    // see `sharpness_kernel`. Only the emitted `sharpness` port is `T`.
    double* sharp_tmp{nullptr};

    cudaStream_t stream;
    std::vector<std::unique_ptr<Allocation>> allocations;

    explicit AutofocusState(cudaStream_t value) : stream(value) {}

    AutofocusState(const AutofocusState&) = delete;
    AutofocusState& operator=(const AutofocusState&) = delete;

    ~AutofocusState() {
      // PGA already makes host decisions. Drain before releasing private MatX allocations;
      // an uncertain completion deliberately retains storage rather than freeing live payloads.
      if (cudaStreamSynchronize(stream) != cudaSuccess)
        for (auto& allocation : allocations) static_cast<void>(allocation.release());
    }

    template <typename U>
    U* allocate(size_t count) {
      const auto bytes = checked_span_multiply(count, sizeof(U));
      auto allocation = std::make_unique<Allocation>(bytes, matx::MATX_DEVICE_MEMORY);
      auto* pointer = static_cast<U*>(allocation->data);
      allocations.push_back(std::move(allocation));
      return pointer;
    }
  };

  // Launch width also sizes shared reduction arrays; keep their seed consistent.
  inline constexpr int kAutofocusBlock = 256;
  inline constexpr int kAutofocusReduceSeed = kAutofocusBlock / 2;

  /// @brief Round and clamp the successively halved image support; FFT length stays unchanged.
  inline int64_t pga_window_width(int64_t n_az, double fraction, int iter) {
    double width = fraction * static_cast<double>(n_az);
    for (int i = 0; i < iter; ++i) {
      width *= 0.5;
    }
    int64_t w = static_cast<int64_t>(std::llround(width));
    if (w < 2) {
      w = 2;
    }
    if (w > n_az) {
      w = n_az;
    }
    return w;
  }

  /// @brief Allocate one functional call's MatX-owned work images and estimator reductions.
  template <typename T>
  void ensure_autofocus_workspace(AutofocusState<T>& state,
                                  int64_t batch,
                                  int64_t n_range,
                                  int64_t n_az) {
    const int64_t n_bins = batch * n_range;
    const int64_t n_pix = n_bins * n_az;
    state.work = state.template allocate<cuda::std::complex<T>>(static_cast<size_t>(n_pix));
    state.candidate = state.template allocate<cuda::std::complex<T>>(static_cast<size_t>(n_pix));
    state.peaks = state.template allocate<int32_t>(static_cast<size_t>(n_bins));
    state.strong = state.template allocate<uint8_t>(static_cast<size_t>(n_bins));
    state.peak_pwr = state.template allocate<T>(static_cast<size_t>(n_bins));
    state.grad = state.template allocate<T>(static_cast<size_t>(batch * n_az));
    state.bin_pwr = state.template allocate<T>(static_cast<size_t>(batch * n_az));
    state.phase_iter = state.template allocate<T>(static_cast<size_t>(batch * n_az));
    state.phase_acc = state.template allocate<T>(static_cast<size_t>(batch * n_az));
    state.counts = state.template allocate<int32_t>(static_cast<size_t>(batch));
    state.p2p = state.template allocate<T>(static_cast<size_t>(batch));
    state.sharp_tmp = state.template allocate<double>(static_cast<size_t>(batch));
  }

  /// @brief Evaluate sine/cosine in the sample component precision.
  template <typename T>
  __device__ void sincos_t(T x, T* s, T* c) {
    if constexpr (std::is_same_v<T, float>) {
      sincosf(x, s, c);
    } else {
      sincos(x, s, c);
    }
  }

  /// @brief Find each range row's brightest bin and strict peak-to-mean eligibility.
  template <typename T>
  __global__ void peak_find_kernel(const cuda::std::complex<T>* in,
                                   int32_t* peaks,
                                   uint8_t* strong,
                                   T* peak_pwr,
                                   int32_t* counts,
                                   int64_t n_bins,
                                   int64_t n_range,
                                   int64_t n_az,
                                   T min_ratio) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_bins) {
      return;
    }
    const int64_t b = idx / n_range;
    const int64_t base = idx * n_az;
    T best = static_cast<T>(-1);
    T sum = static_cast<T>(0);
    int32_t arg = 0;
    for (int64_t a = 0; a < n_az; ++a) {
      const auto z = in[base + a];
      const T p = z.real() * z.real() + z.imag() * z.imag();
      sum += p;
      if (p > best) {
        best = p;
        arg = static_cast<int32_t>(a);
      }
    }
    const T mean = sum / static_cast<T>(n_az);
    peaks[idx] = arg;
    peak_pwr[idx] = best;
    const uint8_t ok =
        (best > min_ratio * mean) ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
    strong[idx] = ok;
    if (ok != 0) {
      atomicAdd(counts + b, 1);
    }
  }

  // Keep the brightest min_scatterers range bins. A 10x peak-to-mean
  // gate on a long azimuth axis marks almost every row (Atlanta aux:
  // 512/512), and averaging those in the LUE cancels the estimate.
  /// @brief Retain the requested brightest eligible rows using the source host selection.
  template <typename T>
  void cap_strong_scatterers(uint8_t* strong,
                             const T* peak_pwr,
                             int32_t* host_counts,
                             int64_t batch,
                             int64_t n_range,
                             int64_t keep,
                             cudaStream_t stream,
                             const std::string& who) {
    if (keep < 1) {
      return;
    }
    bool any = false;
    for (int64_t b = 0; b < batch; ++b) {
      if (host_counts[static_cast<size_t>(b)] > keep) {
        any = true;
      }
    }
    if (!any) {
      return;
    }
    const int64_t n_bins = batch * n_range;
    std::vector<T> pwr(static_cast<size_t>(n_bins));
    std::vector<uint8_t> mask(static_cast<size_t>(n_bins));
    cuda_check(cudaMemcpyAsync(pwr.data(),
                               peak_pwr,
                               static_cast<size_t>(n_bins) * sizeof(T),
                               cudaMemcpyDeviceToHost,
                               stream));
    cuda_check(cudaMemcpyAsync(mask.data(),
                               strong,
                               static_cast<size_t>(n_bins) * sizeof(uint8_t),
                               cudaMemcpyDeviceToHost,
                               stream));
    cuda_check(cudaStreamSynchronize(stream));
    for (int64_t b = 0; b < batch; ++b) {
      const int32_t n = host_counts[static_cast<size_t>(b)];
      if (static_cast<int64_t>(n) <= keep) {
        continue;
      }
      std::vector<int64_t> idx;
      idx.reserve(static_cast<size_t>(n));
      const int64_t base = b * n_range;
      for (int64_t r = 0; r < n_range; ++r) {
        if (mask[static_cast<size_t>(base + r)] != 0) {
          idx.push_back(r);
        }
      }
      std::nth_element(idx.begin(),
                       idx.begin() + static_cast<std::ptrdiff_t>(keep),
                       idx.end(),
                       [&](int64_t i, int64_t j) {
                         return pwr[static_cast<size_t>(base + i)] >
                                pwr[static_cast<size_t>(base + j)];
                       });
      for (size_t k = static_cast<size_t>(keep); k < idx.size(); ++k) {
        mask[static_cast<size_t>(base + idx[k])] = 0;
      }
      host_counts[static_cast<size_t>(b)] = static_cast<int32_t>(keep);
    }
    cuda_check(cudaMemcpyAsync(strong,
                               mask.data(),
                               static_cast<size_t>(n_bins) * sizeof(uint8_t),
                               cudaMemcpyHostToDevice,
                               stream));
    // `mask` dies at the end of this call. The copy is only safe today because
    // CUDA stages a pageable source before returning; sync so it does not
    // depend on that, as every sibling copy in this file already does.
    cuda_check(cudaStreamSynchronize(stream));
  }

  /// @brief Centre eligible peaks at zero and zero samples outside the current image window.
  template <typename T>
  __global__ void circshift_window_kernel(const cuda::std::complex<T>* in,
                                          cuda::std::complex<T>* out,
                                          const int32_t* peaks,
                                          const uint8_t* strong,
                                          int64_t n_bins,
                                          int64_t n_az,
                                          int64_t width) {
    const int64_t n = n_bins * n_az;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
      return;
    }
    const int64_t bin = i / n_az;
    const int64_t a = i - bin * n_az;
    if (strong[bin] == 0) {
      out[i] = cuda::std::complex<T>(static_cast<T>(0), static_cast<T>(0));
      return;
    }
    // Peak → index 0; keep a rectangular window about 0 (wraps).
    const int64_t half = width / 2;
    const int64_t hi = n_az - (width - half);
    if (a >= half && a < hi) {
      out[i] = cuda::std::complex<T>(static_cast<T>(0), static_cast<T>(0));
      return;
    }
    int64_t src = a + static_cast<int64_t>(peaks[bin]);
    src %= n_az;
    if (src < 0) {
      src += n_az;
    }
    out[i] = in[bin * n_az + src];
  }

  // The pair at k = n_fft-1 wraps to bin 0. Those two bins are adjacent *pulses*
  // -- the azimuth-FFT axis is the pulse axis rotated by half the aperture, so
  // bin n-1 and bin 0 straddle the dwell centre -- and zeroing that gradient
  // instead of estimating it left the integration below without the one link it
  // genuinely needed. See integrate_detrend_kernel.
  /// @brief Estimate adjacent complex-spectrum phase gradients across selected range rows.
  template <typename T>
  __global__ void lue_kernel(const cuda::std::complex<T>* spec,
                             T* grad,
                             int64_t batch,
                             int64_t n_range,
                             int64_t n_fft) {
    const int64_t n = batch * n_fft;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
      return;
    }
    const int64_t b = i / n_fft;
    const int64_t k = i - b * n_fft;
    const int64_t k1 = (k + 1) % n_fft;
    T num = static_cast<T>(0);
    T den = static_cast<T>(0);
    for (int64_t r = 0; r < n_range; ++r) {
      const int64_t row = (b * n_range + r) * n_fft;
      const auto g0 = spec[row + k];
      const auto g1 = spec[row + k1];
      num += g1.imag() * g0.real() - g1.real() * g0.imag();
      den += g0.real() * g0.real() + g0.imag() * g0.imag();
    }
    const T eps = static_cast<T>(1e-20);
    grad[b * n_fft + k] = (den > eps) ? (num / den) : static_cast<T>(0);
  }

  /// @brief Sum azimuth-bin power across the current selected/windowed rows.
  template <typename T>
  __global__ void bin_power_kernel(const cuda::std::complex<T>* spec,
                                   T* pwr,
                                   int64_t batch,
                                   int64_t n_range,
                                   int64_t n_az) {
    const int64_t n = batch * n_az;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
      return;
    }
    const int64_t b = i / n_az;
    const int64_t k = i - b * n_az;
    T acc = static_cast<T>(0);
    for (int64_t r = 0; r < n_range; ++r) {
      const auto z = spec[(b * n_range + r) * n_az + k];
      acc += z.real() * z.real() + z.imag() * z.imag();
    }
    pwr[i] = acc;
  }

  /// @brief Find the source low-frequency support containing the requested energy fraction.
  template <typename T>
  __device__ int64_t pga_occupied_nkeep(const T* pwr, int64_t n_az) {
    T tot = static_cast<T>(0);
    for (int64_t k = 0; k < n_az; ++k) {
      tot += pwr[k];
    }
    if (tot <= static_cast<T>(0)) {
      return n_az;
    }
    const T target = static_cast<T>(kPgaOccupiedEnergy) * tot;
    int64_t n_keep = 0;
    T acc = static_cast<T>(0);
    while (n_keep < n_az && acc < target) {
      int64_t k = 0;
      if (n_keep % 2 == 0) {
        k = n_keep / 2;
      } else {
        k = n_az - (n_keep + 1) / 2;
      }
      acc += pwr[k];
      ++n_keep;
    }
    if (n_keep < 2) {
      n_keep = 2;
    }
    if (n_keep < n_az && (n_keep % 2) == 1) {
      ++n_keep;
    }
    if (n_keep > n_az) {
      n_keep = n_az;
    }
    if (static_cast<double>(n_keep) >= kPgaAllBinsFrac * static_cast<double>(n_az)) {
      return n_az;
    }
    return n_keep;
  }

  /// @brief Integrate signed-frequency branches and remove the unobservable affine component.
  template <typename T>
  __global__ void integrate_detrend_kernel(const T* pwr, const T* grad, T* phase, int64_t n_az) {
    const int64_t b = static_cast<int64_t>(blockIdx.x);
    T* phi = phase + b * n_az;
    const T* g = grad + b * n_az;
    const T* bp = pwr + b * n_az;
    // Launched `<<<batch, 1>>>`: the integration is a sequential scan outward
    // from DC and has no parallel form that keeps the anchor. The guard is
    // therefore unreachable today and is kept deliberately, so that widening
    // the launch degrades to "slow but correct" rather than to a race.
    if (threadIdx.x != 0) {
      return;
    }
    const int64_t keep = min(pga_occupied_nkeep(bp, n_az), n_az);
    for (int64_t k = 0; k < n_az; ++k) {
      phi[k] = static_cast<T>(0);
    }
    // Integrate outward from DC along positive and negative signed-frequency branches.
    // The n-1 -> 0 link is adjacent in this order; the two opposite edge bins are not.
    // Scanning raw FFT-bin order would introduce a spurious phase step at the dwell centre.
    const int64_t n_pos = (keep + 1) / 2;
    const int64_t n_neg = keep - n_pos;
    for (int64_t k = 0; k + 1 < n_pos; ++k) {
      phi[k + 1] = phi[k] + g[k];
    }
    for (int64_t j = 0; j < n_neg; ++j) {
      const int64_t k = n_az - 1 - j;
      phi[k] = phi[(k + 1) % n_az] - g[k];
    }
    // Detrend against signed frequency rather than position along the chain,
    // for the same reason: a line in bin index is not a line in pulse index, and
    // removing one would reintroduce a step at the centre. Signed frequency runs
    // -n_neg..n_pos-1 contiguously and is the pulse offset from the dwell
    // centre, so a line in it is the image shift PGA is blind to.
    T sum_p = static_cast<T>(0);
    T sum_x = static_cast<T>(0);
    T sum_xp = static_cast<T>(0);
    T sum_xx = static_cast<T>(0);
    for (int64_t i = 0; i < keep; ++i) {
      const int64_t k = (i < n_pos) ? i : (n_az - 1 - (i - n_pos));
      const T x = static_cast<T>((i < n_pos) ? i : (k - n_az));
      const T p = phi[k];
      sum_p += p;
      sum_x += x;
      sum_xp += x * p;
      sum_xx += x * x;
    }
    const T n = static_cast<T>(keep);
    const T denom = sum_xx - sum_x * sum_x / n;
    T slope = static_cast<T>(0);
    if (denom != static_cast<T>(0)) {
      slope = (sum_xp - sum_x * sum_p / n) / denom;
    }
    const T intercept = (sum_p - slope * sum_x) / n;
    for (int64_t i = 0; i < keep; ++i) {
      const int64_t k = (i < n_pos) ? i : (n_az - 1 - (i - n_pos));
      const T x = static_cast<T>((i < n_pos) ? i : (k - n_az));
      phi[k] -= intercept + slope * x;
    }
  }

  /// @brief Accumulate only corrections accepted by the image sharpness guard.
  template <typename T>
  __global__ void add_phase_kernel(T* acc, const T* iter, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
      acc[i] += iter[i];
    }
  }

  // Export the source's reversal/half-shift of the internal FFT-bin estimate, without negation.
  // Physical pulse mapping additionally requires a qualified sampling/orientation relationship.
  /// @brief Reorder the accepted estimate according to the documented source emission map.
  template <typename T>
  __global__ void fftshift_phase_kernel(const T* in, T* out, int64_t batch, int64_t n_az) {
    const int64_t n = batch * n_az;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
      return;
    }
    const int64_t b = i / n_az;
    const int64_t p = i - b * n_az;
    out[i] = in[b * n_az + (n_az - 1 - p + (n_az + 1) / 2) % n_az];
  }

  /// @brief Apply a sample-precision phase rotation to every range row in spectrum space.
  template <typename T>
  __global__ void mul_phasor_kernel(cuda::std::complex<T>* spec,
                                    const T* phase,
                                    int64_t batch,
                                    int64_t n_range,
                                    int64_t n_az,
                                    T sign) {
    const int64_t n = batch * n_range * n_az;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
      return;
    }
    const int64_t a = i % n_az;
    const int64_t tmp = i / n_az;
    const int64_t b = tmp / n_range;
    T s = 0;
    T c = 0;
    sincos_t(sign * phase[b * n_az + a], &s, &c);
    const auto z = spec[i];
    spec[i] = cuda::std::complex<T>(z.real() * c - z.imag() * s, z.real() * s + z.imag() * c);
  }

  /// @brief Accumulate the unnormalized fourth-power image metric in double precision.
  template <typename T>
  __global__ void sharpness_kernel(const cuda::std::complex<T>* in,
                                   double* out,
                                   int64_t batch,
                                   int64_t pixels) {
    const int64_t b = static_cast<int64_t>(blockIdx.x);
    const cuda::std::complex<T>* row = in + b * pixels;
    // |z|^4 in double regardless of `T`. A backprojected pixel of ~3e7 -- well
    // inside the range these images reach -- overflows float32 on a single
    // term, and once two iterations both read `inf` the accept/reject guard in
    // `run_autofocus` compares equal and stops rejecting anything. That guard
    // is the only thing holding the Kourou result at 0.332 rad instead of
    // 1.295. Summing ~77k wildly-scaled terms per thread also makes a near-tie
    // noise-dominated in single precision, which the same guard then reads as
    // a real improvement.
    double acc = 0.0;
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < pixels;
         i += static_cast<int64_t>(blockDim.x)) {
      const auto z = row[i];
      const double p = static_cast<double>(z.real()) * static_cast<double>(z.real()) +
                       static_cast<double>(z.imag()) * static_cast<double>(z.imag());
      acc += p * p;
    }
    __shared__ double smem[kAutofocusBlock];
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (int offset = kAutofocusReduceSeed; offset > 0; offset >>= 1) {
      if (static_cast<int>(threadIdx.x) < offset) {
        smem[threadIdx.x] += smem[threadIdx.x + offset];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      out[b] = smem[0];
    }
  }

  /// @brief Measure each estimate's phase span for complete-refusal policy.
  template <typename T>
  __global__ void p2p_kernel(const T* phase, T* out, int64_t n_az) {
    const int64_t b = static_cast<int64_t>(blockIdx.x);
    const T* row = phase + b * n_az;
    T lo = row[0];
    T hi = row[0];
    for (int64_t k = static_cast<int64_t>(threadIdx.x); k < n_az;
         k += static_cast<int64_t>(blockDim.x)) {
      const T v = row[k];
      if (!cuda::std::isfinite(v)) {
        lo = -cuda::std::numeric_limits<T>::infinity();
        hi = cuda::std::numeric_limits<T>::infinity();
        continue;
      }
      lo = (v < lo) ? v : lo;
      hi = (v > hi) ? v : hi;
    }
    __shared__ T slo[kAutofocusBlock];
    __shared__ T shi[kAutofocusBlock];
    slo[threadIdx.x] = lo;
    shi[threadIdx.x] = hi;
    __syncthreads();
    for (int offset = kAutofocusReduceSeed; offset > 0; offset >>= 1) {
      if (static_cast<int>(threadIdx.x) < offset) {
        slo[threadIdx.x] = (slo[threadIdx.x + offset] < slo[threadIdx.x])
                               ? slo[threadIdx.x + offset]
                               : slo[threadIdx.x];
        shi[threadIdx.x] = (shi[threadIdx.x + offset] > shi[threadIdx.x])
                               ? shi[threadIdx.x + offset]
                               : shi[threadIdx.x];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      out[b] = shi[0] - slo[0];
    }
  }

  /// @brief Store one initialized double-precision diagnostic trace entry.
  template <typename TOut, typename TIn>
  __global__ void fill_sharpness_kernel(TOut* dest,
                                        const TIn* src,
                                        int64_t batch,
                                        int64_t n_slots,
                                        int64_t slot) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b < batch) {
      dest[b * n_slots + slot] = static_cast<TOut>(src[b]);
    }
  }

  /// @brief Initialize the whole trace for a complete numerical refusal.
  template <typename TOut, typename TIn>
  __global__ void broadcast_sharpness_kernel(TOut* dest,
                                             const TIn* src,
                                             int64_t batch,
                                             int64_t n_slots) {
    const int64_t n = batch * n_slots;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
      dest[i] = static_cast<TOut>(src[i / n_slots]);
    }
  }

  /// @brief Pack an axis-zero azimuth image into the source stage's azimuth-last layout.
  template <typename T>
  __global__ void transpose_to_az_last_kernel(const cuda::std::complex<T>* in,
                                              cuda::std::complex<T>* out,
                                              int64_t batch,
                                              int64_t n_az,
                                              int64_t n_range) {
    // in (batch, n_az, n_range) → out (batch, n_range, n_az)
    const int64_t n = batch * n_range * n_az;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
      return;
    }
    const int64_t a = i % n_az;
    const int64_t tmp = i / n_az;
    const int64_t r = tmp % n_range;
    const int64_t b = tmp / n_range;
    const int64_t src = (b * n_az + a) * n_range + r;
    out[i] = in[src];
  }

  /// @brief Restore axis-zero azimuth layout after image correction.
  template <typename T>
  __global__ void transpose_from_az_last_kernel(const cuda::std::complex<T>* in,
                                                cuda::std::complex<T>* out,
                                                int64_t batch,
                                                int64_t n_az,
                                                int64_t n_range) {
    // in (batch, n_range, n_az) → out (batch, n_az, n_range)
    const int64_t n = batch * n_range * n_az;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
      return;
    }
    const int64_t r = i % n_range;
    const int64_t tmp = i / n_range;
    const int64_t a = tmp % n_az;
    const int64_t b = tmp / n_az;
    const int64_t src = (b * n_range + r) * n_az + a;
    out[i] = in[src];
  }

  /// @brief Copy the source stage's compact complex payload without changing arithmetic.
  template <typename T>
  __global__ void copy_n_kernel(const cuda::std::complex<T>* in,
                                cuda::std::complex<T>* out,
                                int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
      out[i] = in[i];
    }
  }

  // One element per thread: every kernel here indexes with a bare
  // blockIdx.x * blockDim.x + threadIdx.x and no grid-stride loop, so the launch
  // has to cover n exactly. Clamping the grid instead silently drops the tail --
  // on a 2478 x 8000 auxiliary image that was the last 380 range rows, which came
  // back out of image_out as zeros. 65535 is the limit for gridDim.y and .z; .x
  // is capped at 2^31-1 on every GPU this module supports.
  /// @brief Cover all logical elements without silently truncating the launch grid.
  inline int grid_for(int64_t n, int threads) {
    if (n <= 0) {
      return 1;
    }
    const int64_t g = (n + threads - 1) / threads;
    if (g > static_cast<int64_t>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument("AutofocusOp: image is too large to launch over");
    }
    return static_cast<int>(g);
  }

  /// @brief Prepare the source stage's azimuth-last working image.
  template <typename T>
  void copy_to_work(const void* in,
                    AutofocusAzimuthAxis axis,
                    int64_t batch,
                    int64_t rows,
                    int64_t cols,
                    cuda::std::complex<T>* work,
                    int64_t n_range,
                    int64_t n_az,
                    cudaStream_t stream,
                    const std::string& who) {
    constexpr int kT = kAutofocusBlock;
    const int64_t n = batch * n_range * n_az;
    if (axis == AutofocusAzimuthAxis::kU) {
      copy_n_kernel<T>
          <<<grid_for(n, kT), kT, 0, stream>>>(static_cast<const cuda::std::complex<T>*>(in),
                                               work,
                                               n);
      check_cuda("copy to work", who);
      return;
    }
    (void)rows;
    (void)cols;
    transpose_to_az_last_kernel<T>
        <<<grid_for(n, kT), kT, 0, stream>>>(static_cast<const cuda::std::complex<T>*>(in),
                                             work,
                                             batch,
                                             n_az,
                                             n_range);
    check_cuda("transpose to az-last", who);
  }

  /// @brief Publish the requested corrected image in its original axis order.
  template <typename T>
  void copy_from_work(const cuda::std::complex<T>* work,
                      void* out,
                      AutofocusAzimuthAxis axis,
                      int64_t batch,
                      int64_t n_range,
                      int64_t n_az,
                      cudaStream_t stream,
                      const std::string& who) {
    constexpr int kT = kAutofocusBlock;
    const int64_t n = batch * n_range * n_az;
    if (axis == AutofocusAzimuthAxis::kU) {
      copy_n_kernel<T>
          <<<grid_for(n, kT), kT, 0, stream>>>(work, static_cast<cuda::std::complex<T>*>(out), n);
      check_cuda("copy from work", who);
      return;
    }
    transpose_from_az_last_kernel<T>
        <<<grid_for(n, kT), kT, 0, stream>>>(work,
                                             static_cast<cuda::std::complex<T>*>(out),
                                             batch,
                                             n_az,
                                             n_range);
    check_cuda("transpose from az-last", who);
  }

  /// @brief Publish original image, zero phase and a flat trace on complete refusal.
  template <typename T>
  void passthrough_outputs(const void* in,
                           void* image_out,
                           T* phase_out,
                           double* sharpness_out,
                           int64_t batch,
                           int64_t rows,
                           int64_t cols,
                           int64_t n_az,
                           int64_t n_slots,
                           cudaStream_t stream,
                           AutofocusState<T>& state,
                           const std::string& who) {
    const int64_t n_img = batch * rows * cols;
    const size_t img_bytes = static_cast<size_t>(n_img) * sizeof(cuda::std::complex<T>);
    if (image_out)
      cuda_check(cudaMemcpyAsync(image_out, in, img_bytes, cudaMemcpyDeviceToDevice, stream));
    const int64_t n_phase = batch * n_az;
    if (phase_out)
      cuda_check(cudaMemsetAsync(phase_out, 0, static_cast<size_t>(n_phase) * sizeof(T), stream));
    constexpr int kT = kAutofocusBlock;
    sharpness_kernel<T>
        <<<static_cast<int>(batch), kT, 0, stream>>>(static_cast<const cuda::std::complex<T>*>(in),
                                                     state.sharp_tmp,
                                                     batch,
                                                     rows * cols);
    check_cuda("passthrough sharpness", who);
    if (sharpness_out) {
      broadcast_sharpness_kernel<double, double>
          <<<grid_for(batch * n_slots, kT), kT, 0, stream>>>(sharpness_out,
                                                             state.sharp_tmp,
                                                             batch,
                                                             n_slots);
    }
    check_cuda("broadcast sharpness", who);
  }

  // phase_out: (batch, n_az). sharpness_out: (batch, n_iter+1). outcome: what
  // the run did, for the provenance ports; never null.
  /// @brief Refine phase through the source LUE, sharpness acceptance and final span guard.
  template <typename T>
  void run_autofocus(const AutofocusConfig& cfg,
                     AutofocusState<T>& state,
                     const void* in,
                     int64_t batch,
                     int64_t rows,
                     int64_t cols,
                     void* image_out,
                     T* phase_out,
                     double* sharpness_out,
                     AutofocusOutcome* outcome,
                     cudaStream_t stream,
                     const std::string& who) {
    // Set on every exit below, including the three that return early.
    *outcome = AutofocusOutcome{};
    const bool az_u = cfg.azimuth_axis == AutofocusAzimuthAxis::kU;
    const int64_t n_range = az_u ? rows : cols;
    const int64_t n_az = az_u ? cols : rows;
    if (n_az < 2 || n_range < 1) {
      throw std::invalid_argument(who + ": image azimuth axis must have length >= 2");
    }
    if (cfg.num_iterations < 1) {
      throw std::invalid_argument(who + ": num_iterations must be >= 1");
    }
    ensure_autofocus_workspace(state, batch, n_range, n_az);

    cuda::std::complex<T>* work = state.work;
    cuda::std::complex<T>* candidate = state.candidate;
    const int64_t n_bins = batch * n_range;
    const int64_t n_pix = n_bins * n_az;
    const int64_t n_slots = cfg.num_iterations + 1;
    constexpr int kT = kAutofocusBlock;

    copy_to_work<T>(in, cfg.azimuth_axis, batch, rows, cols, work, n_range, n_az, stream, who);

    cuda_check(
        cudaMemsetAsync(state.phase_acc, 0, static_cast<size_t>(batch * n_az) * sizeof(T), stream));

    sharpness_kernel<T>
        <<<static_cast<int>(batch), kT, 0, stream>>>(work, state.sharp_tmp, batch, n_range * n_az);
    check_cuda("sharpness 0", who);
    if (sharpness_out) {
      fill_sharpness_kernel<double, double><<<grid_for(batch, kT), kT, 0, stream>>>(sharpness_out,
                                                                                    state.sharp_tmp,
                                                                                    batch,
                                                                                    n_slots,
                                                                                    0);
    }
    check_cuda("store sharpness 0", who);

    std::vector<double> host_sharp(static_cast<size_t>(batch));
    std::vector<double> host_sharp_new(static_cast<size_t>(batch));
    cuda_check(cudaMemcpyAsync(host_sharp.data(),
                               state.sharp_tmp,
                               static_cast<size_t>(batch) * sizeof(double),
                               cudaMemcpyDeviceToHost,
                               stream));
    cuda_check(cudaStreamSynchronize(stream));

    std::vector<int32_t> host_counts(static_cast<size_t>(batch));
    std::vector<T> host_p2p(static_cast<size_t>(batch));

    for (int iter = 0; iter < static_cast<int>(cfg.num_iterations); ++iter) {
      cuda_check(
          cudaMemsetAsync(state.counts, 0, static_cast<size_t>(batch) * sizeof(int32_t), stream));
      peak_find_kernel<T>
          <<<grid_for(n_bins, kT), kT, 0, stream>>>(work,
                                                    state.peaks,
                                                    state.strong,
                                                    state.peak_pwr,
                                                    state.counts,
                                                    n_bins,
                                                    n_range,
                                                    n_az,
                                                    static_cast<T>(kPgaMinPeakToMean));
      check_cuda("peak find", who);
      cuda_check(cudaMemcpyAsync(host_counts.data(),
                                 state.counts,
                                 static_cast<size_t>(batch) * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost,
                                 stream));
      cuda_check(cudaStreamSynchronize(stream));
      cap_strong_scatterers<T>(state.strong,
                               state.peak_pwr,
                               host_counts.data(),
                               batch,
                               n_range,
                               cfg.min_scatterers,
                               stream,
                               who);
      bool weak = false;
      for (int64_t b = 0; b < batch; ++b) {
        if (host_counts[static_cast<size_t>(b)] < cfg.min_scatterers) {
          weak = true;
        }
      }
      if (weak) {
        if (iter == 0) {
          outcome->termination = AutofocusTermination::kRefusedScatterers;
          passthrough_outputs<T>(in,
                                 image_out,
                                 phase_out,
                                 sharpness_out,
                                 batch,
                                 rows,
                                 cols,
                                 n_az,
                                 n_slots,
                                 stream,
                                 state,
                                 who);
          return;
        }

        outcome->termination = AutofocusTermination::kStoppedScatterers;
        for (int64_t s = iter + 1; s < n_slots; ++s) {
          if (sharpness_out) {
            fill_sharpness_kernel<double, double>
                <<<grid_for(batch, kT), kT, 0, stream>>>(sharpness_out,
                                                         state.sharp_tmp,
                                                         batch,
                                                         n_slots,
                                                         s);
          }
        }
        check_cuda("fill remaining sharpness", who);
        break;
      }

      // The candidate buffer holds windowed data and estimator spectrum first. Once the
      // phase estimate is complete, reuse it for the full-image spectrum and inverse FFT.
      const int64_t width = pga_window_width(n_az, cfg.window_fraction, iter);
      circshift_window_kernel<T><<<grid_for(n_pix, kT), kT, 0, stream>>>(work,
                                                                         candidate,
                                                                         state.peaks,
                                                                         state.strong,
                                                                         n_bins,
                                                                         n_az,
                                                                         width);
      check_cuda("circshift window", who);

      // The window narrows the image support, not the transform: FFT the full
      // n_az line with its zeros so adjacent bins stay one phase-history sample
      // apart. See the header note on why packing to `width` loses the edges.
      fft_matrix<T>(candidate, candidate, n_range, n_az, false, stream);

      lue_kernel<T><<<grid_for(batch * n_az, kT), kT, 0, stream>>>(candidate,
                                                                   state.grad,
                                                                   batch,
                                                                   n_range,
                                                                   n_az);
      check_cuda("LUE gradient", who);
      bin_power_kernel<T><<<grid_for(batch * n_az, kT), kT, 0, stream>>>(candidate,
                                                                         state.bin_pwr,
                                                                         batch,
                                                                         n_range,
                                                                         n_az);
      check_cuda("azimuth-FFT bin power", who);

      integrate_detrend_kernel<T><<<static_cast<int>(batch), 1, 0, stream>>>(state.bin_pwr,
                                                                             state.grad,
                                                                             state.phase_iter,
                                                                             n_az);
      check_cuda("integrate detrend", who);

      // Keep the accepted image untouched until candidate sharpness has been checked.
      // Both images already have owned storage; accepting needs only a local pointer swap.
      fft_matrix<T>(work, candidate, n_range, n_az, false, stream);
      mul_phasor_kernel<T><<<grid_for(n_pix, kT), kT, 0, stream>>>(candidate,
                                                                   state.phase_iter,
                                                                   batch,
                                                                   n_range,
                                                                   n_az,
                                                                   static_cast<T>(-1));
      check_cuda("apply phase", who);
      fft_matrix<T>(candidate, candidate, n_range, n_az, true, stream);

      sharpness_kernel<T><<<static_cast<int>(batch), kT, 0, stream>>>(candidate,
                                                                      state.sharp_tmp,
                                                                      batch,
                                                                      n_range * n_az);
      check_cuda("sharpness iter", who);
      cuda_check(cudaMemcpyAsync(host_sharp_new.data(),
                                 state.sharp_tmp,
                                 static_cast<size_t>(batch) * sizeof(double),
                                 cudaMemcpyDeviceToHost,
                                 stream));
      cuda_check(cudaStreamSynchronize(stream));
      bool drop = false;
      for (int64_t b = 0; b < batch; ++b) {
        if (!std::isfinite(host_sharp_new[static_cast<size_t>(b)]) ||
            !std::isfinite(host_sharp[static_cast<size_t>(b)]))
          curf::detail::unsupported("PGA produced a nonfinite sharpness metric");
        if (host_sharp_new[static_cast<size_t>(b)] < host_sharp[static_cast<size_t>(b)]) {
          drop = true;
        }
      }
      if (drop) {
        // Nothing accepted yet means nothing applied at all, which is a refusal;
        // a drop after at least one accepted iteration is ordinary convergence.
        outcome->termination = (iter == 0) ? AutofocusTermination::kRefusedSharpness
                                           : AutofocusTermination::kConverged;
        cuda_check(cudaMemcpyAsync(state.sharp_tmp,
                                   host_sharp.data(),
                                   static_cast<size_t>(batch) * sizeof(double),
                                   cudaMemcpyHostToDevice,
                                   stream));
        for (int64_t s = iter + 1; s < n_slots; ++s) {
          if (sharpness_out) {
            fill_sharpness_kernel<double, double>
                <<<grid_for(batch, kT), kT, 0, stream>>>(sharpness_out,
                                                         state.sharp_tmp,
                                                         batch,
                                                         n_slots,
                                                         s);
          }
        }
        check_cuda("fill remaining sharpness", who);
        break;
      }
      std::swap(work, candidate);
      host_sharp = host_sharp_new;
      add_phase_kernel<T><<<grid_for(batch * n_az, kT), kT, 0, stream>>>(state.phase_acc,
                                                                         state.phase_iter,
                                                                         batch * n_az);
      check_cuda("accumulate phase", who);
      // Counted here rather than from the loop index: this is the only point an
      // iteration's phase enters the estimate.
      ++outcome->iterations_accepted;
      if (outcome->iterations_accepted == cfg.num_iterations) {
        outcome->termination = AutofocusTermination::kBudgetExhausted;
      }
      if (sharpness_out) {
        fill_sharpness_kernel<double, double>
            <<<grid_for(batch, kT), kT, 0, stream>>>(sharpness_out,
                                                     state.sharp_tmp,
                                                     batch,
                                                     n_slots,
                                                     iter + 1);
      }
      check_cuda("store sharpness iter", who);
    }

    p2p_kernel<T><<<static_cast<int>(batch), kT, 0, stream>>>(state.phase_acc, state.p2p, n_az);
    check_cuda("phase peak-to-peak", who);
    cuda_check(cudaMemcpyAsync(host_p2p.data(),
                               state.p2p,
                               static_cast<size_t>(batch) * sizeof(T),
                               cudaMemcpyDeviceToHost,
                               stream));
    cuda_check(cudaStreamSynchronize(stream));
    for (const auto span : host_p2p)
      if (!std::isfinite(span)) curf::detail::unsupported("PGA produced a nonfinite phase span");
    if (std::isfinite(cfg.max_correction)) {
      bool over = false;
      for (int64_t b = 0; b < batch; ++b) {
        if (static_cast<double>(host_p2p[static_cast<size_t>(b)]) > cfg.max_correction) {
          over = true;
        }
      }
      if (over) {
        // The estimate is discarded along with the iterations that built it, so
        // the count goes back to zero to match the zero phase_correction emitted.
        outcome->termination = AutofocusTermination::kRefusedMaxCorrection;
        outcome->iterations_accepted = 0;
        passthrough_outputs<T>(in,
                               image_out,
                               phase_out,
                               sharpness_out,
                               batch,
                               rows,
                               cols,
                               n_az,
                               n_slots,
                               stream,
                               state,
                               who);
        return;
      }
    }

    if (image_out)
      copy_from_work<T>(work, image_out, cfg.azimuth_axis, batch, n_range, n_az, stream, who);
    // Image correction acts in its spectrum domain. The exported error has the source's
    // different axis order; explicit physical mapping must precede subtraction from profiles.
    if (phase_out)
      fftshift_phase_kernel<T>
          <<<grid_for(batch * n_az, kT), kT, 0, stream>>>(state.phase_acc, phase_out, batch, n_az);
    check_cuda("fftshift phase onto the pulse axis", who);
  }

}  // namespace curf::detail::pga

#endif  // CURF_SRC_DETAIL_AUTOFOCUS_MATH_HPP_
