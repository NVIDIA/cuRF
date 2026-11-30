<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Process pulsed or FMCW returns

Run the standalone [pulse-Doppler](../../../examples/core/pulse-doppler/README.md)
or [FMCW range–Doppler](../../../examples/core/fmcw-range-doppler/README.md)
example to see these operations on caller-owned buffers and verify the
physical peak against a known input.

Start with complex receive samples indexed by pulse and fast time, a sampled transmit
reference, and the actual sampling and pulse timings. The
[pulse-Doppler reference](../../reference/core/pulse-doppler.md) defines the
supported layouts and lag selection.

1. Choose the physical lag interval you want to retain. Configure pulse compression
   using the reference and that interval. Check the reference and output requirements
   before allocating the output.
2. Compress each pulse into a complex range profile. Inspect the operation's status.
3. Use the [Doppler FFT](../../reference/core/spectral.md) along the pulse axis.
   Choose a slow-time window, FFT length, normalization, and bin order. Match the bin
   order when constructing the Doppler axis.
4. Use the [pulsed axis helpers](../../../include/curf/coordinates/pulsed_axes.hpp)
   to interpret the lag and Doppler bins using the sample spacing, pulse timing,
   and wavelength. Keep the signed velocity convention with your result.

The following helper accepts caller-provided device tensors. For dense complex
float32 input shaped `[channel, pulse, fast time]`, use complex tensors of the
same shape for `profiles` and `map`. Provide one complex reference vector and
one scalar device `uint32` reference status. The defaults retain input-length
range profiles and return centered Doppler bins.

```cpp
#include <curf/signal/pulse_compression.hpp>
#include <curf/signal/spectral.hpp>

void pulse_doppler(const DLTensor& input, const DLTensor& reference,
                   DLTensor& profiles, DLTensor& map, DLTensor& reference_status,
                   cudaStream_t stream) {
  curf::signal::pulse_compress<float>(input, reference, profiles, reference_status, stream);
  curf::signal::doppler_fft<float>(profiles, map, stream);
}
```

Read the reference status after stream completion before interpreting the result.
A call can accept the tensor metadata even when the supplied reference samples
later produce an invalid per-reference status.

## Form a range–Doppler map from FMCW ramps

Start with dechirped complex samples. Identify the fast-time samples within each ramp
and the slow-time ramp axis for each receive channel. Record ADC spacing, ramp interval,
chirp slope, carrier frequency, and mixer sign with the data.

1. Select ramps with a common slope and timing. For scheduled TDM, keep the transmit
   firing schedule with the samples and use the corresponding virtual-array and
   compensation operations. For DDM, follow the [DDM workflow](../../reference/core/ddm.md).
2. Window and transform the fast-time samples. Choose FFT length and ordering to match
   the selected beat-frequency bins. Keep the range mapping consistent with mixer sign
   and chirp slope.
3. Window and transform slow time at each retained range bin. Use the spacing of the
   samples in that transform when deriving its signed Doppler axis.
4. Keep the complex output for coherent operations, or compute power for display or
   detection. Carry the physical axes and output order with either result.

For dense, complex float32 `[channel, ramp, sample]` tensors, the default
`range_fft` transforms the last axis and returns natural-order frequency bins.
The default `doppler_fft` transforms the ramp axis and centers its bins.

```cpp
#include <curf/signal/spectral.hpp>

void range_doppler(const DLTensor& dechirped, DLTensor& range, DLTensor& map,
                   cudaStream_t stream) {
  curf::signal::range_fft<float>(dechirped, range, stream);
  curf::signal::doppler_fft<float>(range, map, stream);
}
```

Use disjoint buffers. Here both transforms keep the input axis lengths. For
windowing, padding, or a different ordering, use the configurable overloads
and their requirements queries.

Use the [spectral reference](../../reference/core/spectral.md) for the checked
operations and supported layouts, and [FMCW axes](../../reference/core/fmcw-generation.md)
for the conversion and sign conventions.
