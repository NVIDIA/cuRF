// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Receiver front end model: IQ demodulator and ADC.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>

namespace lab {
  /** An IQ demodulator with gain and phase imbalance followed by a two-rail ADC. */
  class FrontEnd {
   public:
    /**
     * @param q_gain_db    gain of the Q rail relative to the I rail, dB
     * @param q_skew_deg   phase error of the Q rail's local oscillator, degrees
     * @param bits         ADC resolution per rail
     * @param span_vpp     ADC input span per rail, volts peak to peak
     */
    FrontEnd(double q_gain_db, double q_skew_deg, int bits, double span_vpp)
        : gain_(std::pow(10.0, q_gain_db / 20.0)),
          skew_(q_skew_deg * 3.14159265358979323846 / 180.0),
          lsb_(span_vpp / std::ldexp(1.0, bits)),
          top_(std::ldexp(1.0, bits - 1) - 1.0),
          bottom_(-std::ldexp(1.0, bits - 1)) {}

    /** One sample: baseband volts in, signed ADC codes out (I in real, Q in imag). */
    std::complex<double> convert(std::complex<double> volts) const {
      const double i = volts.real();
      const double q = gain_ * (volts.imag() * std::cos(skew_) + volts.real() * std::sin(skew_));
      return {code(i), code(q)};
    }

    /** Volts per ADC code. */
    double lsb() const { return lsb_; }

   private:
    double code(double volts) const {
      return std::min(std::max(std::round(volts / lsb_), bottom_), top_);
    }

    double gain_, skew_, lsb_, top_, bottom_;
  };
}  // namespace lab
