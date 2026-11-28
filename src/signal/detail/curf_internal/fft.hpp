// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief In-place FP64 host FFT of any length: iterative radix 2 for powers of two, Bluestein's
 * chirp-z form through a radix-2 convolution otherwise.
 *
 * Both directions compute the unscaled sum
 *
 *   X[k] = sum_{n=0}^{N-1} x[n] exp(s j 2 pi k n / N),  s = -1 (forward) or +1 (inverse),
 *
 * so an inverse after a forward returns N x; divide by N where the unitary pair is wanted.
 * Every radix-2 twiddle is evaluated directly from its angle, and the Bluestein chirp angle
 * uses n^2 mod 2N, so large lengths lose no phase accuracy. The transforms run on the host
 * and are meant for setup-time work and test references, not for per-frame processing.
 */
#pragma once

#include <complex>
#include <cstddef>
#include <vector>

namespace curf::internal {
  /** Sign of the exponent; neither direction scales the result. */
  enum class FftDirection {
    forward,  ///< exp(-j 2 pi k n / N)
    inverse,  ///< exp(+j 2 pi k n / N), unscaled
  };

  /**
   * A transform of one length and direction with its twiddles (and, for a length that is not a
   * power of two, the Bluestein chirp and kernel spectrum) computed once. transform() uses
   * scratch held by the plan, so one plan must not transform on two threads at once.
   */
  class FftPlan {
   public:
    FftPlan(std::size_t length, FftDirection direction);

    std::size_t size() const noexcept { return length_; }

    /** Transforms values[0] .. values[size() - 1] in place. */
    void transform(std::complex<double>* values);

   private:
    std::size_t length_;
    // Radix-2 twiddles of every stage, stage after stage: half of the stage's length each.
    std::vector<std::complex<double>> twiddles_;
    // Bluestein only: the chirp, the spectrum of its conjugate, the padded length's forward
    // and inverse twiddles and the padded work line.
    std::vector<std::complex<double>> chirp_;
    std::vector<std::complex<double>> kernel_spectrum_;
    std::vector<std::complex<double>> padded_forward_;
    std::vector<std::complex<double>> padded_inverse_;
    std::vector<std::complex<double>> work_;
  };

  /** In-place transform of values.size() values (unscaled in both directions). */
  void fft(std::vector<std::complex<double>>& values, FftDirection direction);

  /**
   * In-place 2D transform of a row-major rows x columns array, element (r, c) at
   * values[r * columns + c]: every row, then every column. Unscaled in both directions.
   * values.size() must equal rows * columns.
   */
  void fft_2d(std::vector<std::complex<double>>& values,
              std::size_t rows,
              std::size_t columns,
              FftDirection direction);
}  // namespace curf::internal
