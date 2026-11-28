// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SIGNAL_FFT_H_
#define CURF_SIGNAL_FFT_H_
#include <stdint.h>
/** @brief Forward/backward scaling conventions, shared by spectral and SAR transforms. */
typedef uint32_t curf_fft_normalization;
#define CURF_FFT_BACKWARD UINT32_C(1)
#define CURF_FFT_ORTHO UINT32_C(2)
#define CURF_FFT_FORWARD UINT32_C(3)
/** @brief Natural FFT bin order or odd/even fftshift order. */
typedef uint32_t curf_spectrum_ordering;
#define CURF_SPECTRUM_UNCENTERED UINT32_C(1)
#define CURF_SPECTRUM_CENTERED UINT32_C(2)
#endif
