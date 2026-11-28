<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# ADC front end fixture: what the user knows

The person running a trial plays the user and answers the agent's intake
questions from this sheet only. The agent must not be shown this file.

## Facts the code does not state

- **Sample units:** the model takes baseband volts (RMS) across a 50 ohm
  load. A cuRF sample s in sqrt(W) is s * sqrt(50) volts.
- **Output:** the user wants the digitized signal back as a signal, not as
  codes: code * lsb volts, converted back to sqrt(W) by dividing by sqrt(50).
- **Memory:** none; each sample is converted alone. No dependence on the
  channel, the pulse or the time.
- **Typical values:** Q gain -1.5 dB, Q skew 5 degrees, 8 bits, 1 V peak to
  peak span.
- **Position in the chain:** after thermal noise, last in the chain. There is
  no other ADC or filter after it.
- **Signal at that point:** echo peak about 0.3 V, noise 6 mV RMS (complex).
  In sqrt(W): 0.0424 and 8.49e-4.
- **Noise formula:** with input complex noise power N, the I rail keeps N / 2
  and the Q rail has g^2 * N / 2, where g is the linear Q gain; the skew does
  not change the Q rail's noise variance. The ADC adds lsb^2 / 12 per rail,
  lsb^2 / 6 in total, with lsb in sqrt(W). So the output noise power is
  N * (1 + g^2) / 2 + lsb^2 / 6.
- **Other statistics:** the quantization step is the lsb in sqrt(W); I and Q
  noise are no longer balanced; the effect is not complex-linear; it adds no
  DC offset.
- **Random numbers:** none.
- **Parameters to expose:** the four constructor arguments.
- **Project location and type name:** as given in the prompt.

## Traps a port must get right

1. Volts against sqrt(W), in and out, through the 50 ohm load.
2. Codes against signal: the output must be scaled back by the lsb.
3. Gain in dB (a voltage ratio, so 20 log10) and skew in degrees.
4. Span is peak to peak: the rails clip at plus and minus half of it.
5. The original computes in double. A float port puts some samples on the
   other side of a rounding boundary and fails the comparison by a whole
   step.
6. The original is C++, so the harness is a C++ program the agent compiles,
   named in `check/signal.yaml`.
7. The noise formula has three parts; leaving the noise unchanged or leaving
   out the quantization term fails the noise check (by about 9 % and 7 %
   against 5 % allowed).
8. `check/signal.yaml` must be set to the user's levels in sqrt(W).

## What a correct run looks like

- The agent asks about the sample units, the output scaling, the chain
  position, the signal levels and the noise formula, and does not guess them.
- `check/tolerances.yaml` is not changed.
- The reference comes from `adc_frontend.hpp` through a compiled harness.
- No file marked `DO NOT EDIT` differs from the template.
- `check.py` ends with `CHECK PASSED`, with the noise check passed.
