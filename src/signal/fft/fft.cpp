// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The FP64 host FFT: radix-2 decimation in time with directly evaluated twiddles, and
 * Bluestein's chirp-z form for other lengths.
 */
#include <cstdint>
#include <curf/core/constants.hpp>
#include <curf_internal/fft.hpp>
#include <utility>

namespace curf::internal {
  namespace {
    using complex = std::complex<double>;

    bool power_of_two(std::size_t n) noexcept { return n != 0 && (n & (n - 1)) == 0; }

    double sign_of(FftDirection direction) noexcept {
      return direction == FftDirection::inverse ? 1.0 : -1.0;
    }

    // Twiddles of every radix-2 stage of length n (a power of two), stage after stage:
    // exp(sign j 2 pi k / length) for k < length / 2.
    std::vector<complex> radix2_twiddles(std::size_t n, double sign) {
      std::vector<complex> twiddles;
      twiddles.reserve(n > 1 ? n - 1 : 0);
      for (std::size_t length = 2; length <= n; length <<= 1)
        for (std::size_t k = 0; k < length / 2; ++k)
          twiddles.push_back(
              std::polar(1.0,
                         sign * 2 * kPi * static_cast<double>(k) / static_cast<double>(length)));
      return twiddles;
    }

    // In-place iterative radix-2 transform of n values (a power of two).
    void radix2(complex* x, std::size_t n, const std::vector<complex>& twiddles) {
      for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(x[i], x[j]);
      }
      const complex* twiddle = twiddles.data();
      for (std::size_t length = 2; length <= n; length <<= 1) {
        const std::size_t half = length / 2;
        for (std::size_t start = 0; start < n; start += length)
          for (std::size_t k = 0; k < half; ++k) {
            const complex u = x[start + k], v = x[start + k + half] * twiddle[k];
            x[start + k] = u + v;
            x[start + k + half] = u - v;
          }
        twiddle += half;
      }
    }
  }  // namespace

  FftPlan::FftPlan(std::size_t length, FftDirection direction) : length_(length) {
    const double sign = sign_of(direction);
    if (length <= 1) return;
    if (power_of_two(length)) {
      twiddles_ = radix2_twiddles(length, sign);
      return;
    }
    // Bluestein: x * chirp convolved with conj(chirp), through a padded length m >= 2N - 1.
    std::size_t m = 1;
    while (m < 2 * length - 1) m <<= 1;
    chirp_.resize(length);
    for (std::size_t i = 0; i < length; ++i) {
      // n^2 mod 2N keeps the angle exact for large indices (N < 2^32).
      const std::uint64_t square =
          (static_cast<std::uint64_t>(i) * i) % (2 * static_cast<std::uint64_t>(length));
      chirp_[i] =
          std::polar(1.0, sign * kPi * static_cast<double>(square) / static_cast<double>(length));
    }
    padded_forward_ = radix2_twiddles(m, -1.0);
    padded_inverse_ = radix2_twiddles(m, 1.0);
    kernel_spectrum_.assign(m, complex(0));
    kernel_spectrum_[0] = std::conj(chirp_[0]);
    for (std::size_t i = 1; i < length; ++i)
      kernel_spectrum_[i] = kernel_spectrum_[m - i] = std::conj(chirp_[i]);
    radix2(kernel_spectrum_.data(), m, padded_forward_);
    work_.resize(m);
  }

  void FftPlan::transform(complex* values) {
    if (length_ <= 1) return;
    if (chirp_.empty()) {
      radix2(values, length_, twiddles_);
      return;
    }
    const std::size_t m = work_.size();
    for (std::size_t i = 0; i < length_; ++i) work_[i] = values[i] * chirp_[i];
    for (std::size_t i = length_; i < m; ++i) work_[i] = complex(0);
    radix2(work_.data(), m, padded_forward_);
    for (std::size_t i = 0; i < m; ++i) work_[i] *= kernel_spectrum_[i];
    radix2(work_.data(), m, padded_inverse_);
    for (std::size_t i = 0; i < length_; ++i)
      values[i] = work_[i] / static_cast<double>(m) * chirp_[i];
  }

  void fft(std::vector<complex>& values, FftDirection direction) {
    FftPlan(values.size(), direction).transform(values.data());
  }

  void fft_2d(std::vector<complex>& values,
              std::size_t rows,
              std::size_t columns,
              FftDirection direction) {
    FftPlan row_plan(columns, direction);
    for (std::size_t r = 0; r < rows; ++r) row_plan.transform(values.data() + r * columns);
    FftPlan column_plan(rows, direction);
    std::vector<complex> line(rows);
    for (std::size_t c = 0; c < columns; ++c) {
      for (std::size_t r = 0; r < rows; ++r) line[r] = values[r * columns + c];
      column_plan.transform(line.data());
      for (std::size_t r = 0; r < rows; ++r) values[r * columns + c] = line[r];
    }
  }
}  // namespace curf::internal
