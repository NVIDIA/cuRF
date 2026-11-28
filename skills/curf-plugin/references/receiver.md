<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Receiver track reference

Contents: [What the plug-in is](#what-the-plug-in-is),
[What cannot be done](#what-cannot-be-done), [Intake](#intake),
[Conventions](#conventions), [Porting](#porting),
[Position in the receive chain](#position-in-the-receive-chain),
[Reference file from other languages](#reference-file-from-other-languages),
[The checks](#the-checks), [When a step fails](#when-a-step-fails),
[Project layout](#project-layout).

## What the plug-in is

The plug-in registers one model type that implements cuRF's
`IReceiverEffect` interface, version 1.0. A pipeline binds it in the `effects`
list of a `curf.simulation.stage.receive` stage, which applies the effects
in list order to the received signal. For every block of pulses the stage
calls the plug-in, which runs the effect's `apply_sample()` function once per
sample on the GPU.

`apply_sample()` is written once, in `src/effect.hpp`, in plain C++. The
template compiles it for the GPU inside the plug-in and for the host inside
the check tool, so the same code is checked and run.

Your files are listed by `new_project.py` and under "Project layout". You
write each one whole. The others are fixed, and the scripts refuse a project
in which one was changed.

## What cannot be done

| The user wants | Why not | What to tell the user |
|---|---|---|
| A filter, a delay, AGC, or any effect whose output depends on other samples or earlier pulses | The template calls the effect with one sample at a time and keeps no memory. | cuRF ships a receiver filter (`curf.receiver_hw.filter`). Other effects with memory need a hand-written `IReceiverEffect`; see the SDK's model author guide. |
| An effect on stepped-frequency data | The template accepts time-domain samples only (pulsed fast time and dechirped FMCW). | Not available. |
| Resampling, decimation, or integer ADC codes as output | The receive stage refuses an effect that changes the domain or the data type, and its buffer keeps the window's sample count; the template keeps the sample rate. | Keep complex float samples; a quantizer returns the level value, not the code. |
| An effect that differs per channel in a way the code cannot index | `apply_sample()` gets the channel index and can branch on it, but parameters are scalars. | Use one parameter per channel, for a small fixed number of channels. |
| Random effects (jitter, added noise) reproducible sample by sample | `apply_sample()` gets a seed and the sample's indices, and has no random generator. | Hash the seed with the indices in `apply_sample()`; the noise it adds must be reported in `describe_output()`. |
| A new waveform, antenna, propagation loss or processing step | Those are other interfaces; this skill does not cover them. | The SDK's model author guide covers them. |

## Intake

Fill in every row before creating the project. In the Source column write the line
of the user's code that states the answer (file and line number), or `ASK`. An
answer you worked out, assumed or find likely is `ASK`: put it to the user as a
question, with your guess if you have one. Do not start step 3 while a row says
`ASK` and the user has not answered it.

| # | Question | Answer | Source |
|---|---|---|---|
| 1 | Language of the original code, and the function that applies the effect | | |
| 2 | Can the original run on this machine? (If not, the user must supply the reference files.) | | |
| 3 | Inputs of that function besides the samples: name, meaning, unit, typical value | | |
| 4 | Does the output sample depend only on the same input sample? (If it reads neighbors, a history buffer or a running state: see "What cannot be done".) | | |
| 5 | Unit and scale of the samples the original expects: volts, sqrt(W), ADC counts, normalized to full scale. How does 1.0 in the original relate to sqrt(W)? | | |
| 6 | Does the effect depend on the channel, the pulse number or the time within the pulse? | | |
| 7 | Where does the effect sit in the receive chain: before or after thermal noise, before or after the filter, before or after the ADC? | | |
| 8 | Signal level at that point in the user's system: peak echo and noise RMS, in sqrt(W) (for `check/signal.yaml`) | | |
| 9 | Does the effect change the noise power of the signal? By what formula? | | |
| 10 | Does it quantize (what step), unbalance I and Q, add a DC offset, or act nonlinearly? | | |
| 11 | Does it use random numbers? | | |

From row 3, list the parameters to expose: every scalar input the user may
want to change from a pipeline file, each with a unit and bounds. Constants
inside the effect stay constants. Show the list to the user.

Row 9 is physics the code usually does not contain. If the user cannot give a
formula, say that the plug-in will report the input noise power unchanged and
that the noise check will show whether that holds.

## Conventions

These are fixed by cuRF. The harness and `apply_sample()` must both follow
them.

- **Samples:** complex, 32-bit float I and Q, in sqrt(W): the squared
  magnitude of a sample is power in watts. Convert the original's unit (volts
  across a load, counts, full-scale fractions) in the harness and in
  `make_constants()`, not by changing the original.
- **Order:** samples are ordered channel, then pulse (receive window), then
  fast-time sample.
- **Context:** `at.channel`, `at.pulse` and `at.sample` are zero-based
  indices; `at.pulse` counts receive windows from the start of the collection.
  `at.time_s` is the time of the sample after the window's reference time.
  `at.seed` is the `seed` parameter.
- **Zero in, zero out:** if the effect turns an exact zero into something
  else (an offset, a mid-rise quantizer), cuRF treats it as adding DC and
  refuses it after a blanking effect.

## Porting

### Parameters

`src/parameters.def` holds one line per parameter and nothing else but
comments:

```text
PARAM(real, full_scale_sqrt_w, none, "Full-scale level of each rail, sqrt(W).", 1.0, 0.0, 1e12)
PARAM(integer, bits, none, "Resolution, bits.", 12, 1, 24)
```

The fields are kind, name, dimension, description, default, minimum, maximum.
The comment at the top of the file explains each. The names must be exactly
the names used in `check/case.yaml`. `seed` exists already; do not list it.

### Constants

`src/effect.hpp` defines `struct Constants`: what `apply_sample()` needs, as
plain numbers. Fill it in `make_constants()` in `src/model.cpp`: convert
units, turn dB into linear gain, work out step sizes. Throw
`std::invalid_argument("message")` for a parameter combination that makes no
sense.

### apply_sample()

`src/effect.hpp` also defines the effect itself, after `Constants`:

```cpp
PLUGIN_MODEL_DEVICE inline Sample apply_sample(const Constants& constants, Sample in,
                                              const SampleContext& at);
```

It returns the output sample for one input sample. Rules:

- Use only `in`, `constants` and `at`. No other samples, no globals, no state.
- Use the precision the original uses. Samples arrive and leave as 32-bit
  floats, but if the original computes in double and rounds, clips or
  compares with a threshold (a quantizer, a limiter), convert `in.re` and
  `in.im` to `double`, compute in `double`, and convert the result back.
  In float, a sample near a rounding boundary lands on the other side and
  the output differs by a whole step.
- Use the C math functions: `sqrt`, `fabs`, `fmin`, `fmax`, `floor`, `round`,
  `cos`, `sin`, `exp`, `log`, `tanh`, `atan2`, or their float forms with an
  `f` suffix. They exist on the GPU and on the host. `std::min`, `std::max`,
  `std::clamp`, `std::abs` and most of the C++ standard library exist only
  on the host: the build refuses them in `apply_sample()`.
- No printing, files, exceptions, memory allocation, `std::` containers or
  strings.
- Keep `PLUGIN_MODEL_DEVICE inline` in front of it, and put helper functions
  it calls in the same file with the same two words in front.

### describe_output()

`src/model.cpp` defines it. It returns the statistics of the signal after the
effect, given those before it (`in`), using the formulas from intake rows 9
and 10:

| Field | Set it when |
|---|---|
| `noise_power` | The effect scales or adds noise. A gain g multiplies it by g squared. A quantizer of step D per rail adds D squared / 6. |
| `noise_bandwidth_hz` | Almost never for a per-sample effect; leave it. |
| `quantization_step` | The effect quantizes: the step per rail, in sqrt(W). |
| `proper_noise` | Set false when I and Q noise no longer have equal variance. |
| `complex_linear` | Set false for anything but a complex gain or phase: unequal rail gains, clipping, any nonlinearity, quantization. |
| `dc_free` | Set false when the effect adds a constant offset. |

Start from `SignalStatistics out = in;` and change only what the effect
changes. Later effects in the chain rely on these values, and the check
compares `noise_power` with the noise measured in the plug-in's output.

### Existing C++ code

Do not rewrite it if it can be compiled for the GPU: a header-only function
of plain arithmetic can be included in `src/effect.hpp` and called from
`apply_sample()`, with `PLUGIN_MODEL_DEVICE` in front of it. Code that uses
the standard library, classes with virtual functions or its own state cannot
run in a kernel; port its arithmetic into `apply_sample()` instead.

## Position in the receive chain

Effects run in list order. cuRF's own effects refuse some positions when
the pipeline is composed, with a message that names them, not the plug-in:

| Shipped effect | Refuses |
|---|---|
| Receive gate | input that already has noise, DC or blanking |
| STC (`curf.receiver_hw.stc`) | input with receiver noise, quantized input |
| Thermal noise | blanked input |
| IQ imbalance | input that is no longer complex-linear, noise that is not proper |
| DC offset | blanked input |
| Filter (`curf.receiver_hw.filter`) | quantized input; noise whose bandwidth is not the sample rate |
| ADC (`curf.receiver_hw.adc`) | quantized input |
| Blanking | blanked input |

The usual order is: gate, STC, thermal noise, phase error, filter, gain, IQ
imbalance, DC offset, ADC, correction, blanking.

Consequences for the plug-in:

- If `describe_output()` sets `complex_linear` false, a shipped IQ imbalance
  effect later in the chain refuses the signal. Put the plug-in after it.
- If it sets a `quantization_step`, a shipped filter or ADC later in the
  chain refuses the signal.
- If it reports noise (`noise_power` above zero), a shipped STC later in the
  chain refuses the signal.
- If it changes zero samples, it must come before blanking.

Place the effect where the user said it sits physically (intake row 7), with
`insert.py --after NAME` or `--before NAME`. If the user has no preference,
omit both: the effect goes at the end of the list. The checks themselves run
it directly after thermal noise, or on a noise-free signal when
`noise_rms_sqrt_w` is 0.

## Reference file from other languages

A sample file (`.c64`) holds complex samples as little-endian 32-bit float
pairs, real then imaginary, with no header, ordered channel, pulse, sample.
Its layout file (`.txt`) has one `name: value` per line: `n_ch`, `n_pulse`,
`n_samp`, `first_pulse` (the index of the file's first pulse), `axis0_s` (time
of sample 0 after the window's reference time) and `sample_rate_hz`.

The harness is any program that takes three arguments,
`<input.c64> <input.txt> <output.c64>`, applies the original code with the
parameter values of `check/case.yaml`, and writes the output in the layout of
the input. Put the command that runs it in `check/harness.txt`, on one line;
`check.py` runs it from the project directory on the pipeline's samples. Run
it once by hand on `check/input.c64` and `check/input.txt` to write
`check/reference.c64`.

- **Python:** the template's `original/harness.py` is that program. You only
  write `original/call_original.py`.
- **MATLAB:** write a script in `original/` that takes the three arguments and name
  it in `check/harness.txt`. `fread(f, [2, Inf], 'single')` gives the real and imaginary
  rows; write with `fwrite(f, [real(y(:)).'; imag(y(:)).'], 'single')`.
- **C++:** the template has a ready harness in `original/cpp_harness/`. Do
  these four things and nothing else:
  1. Copy the user's code into `original/`.
  2. Write `original/cpp_harness/harness.cpp` whole, from the example in it:
     include the user's header, read the parameters from the case, call the
     original code, and convert its output. The example replaces each sample in place, in sqrt(W).
  3. Write `check/harness.txt` with the one line
     `bash original/cpp_harness/run.sh`.
  4. Run `bash original/cpp_harness/run.sh` from the project directory. It
     compiles `harness.cpp` when anything in `original/` has changed and
     writes the reference file.

  Leave `harness_io.hpp` and `run.sh` as they are: they read and write the
  files and take the arguments `check.py` passes. `original/harness.py` and
  `original/call_original.py` are then not used; leave or delete them. If the
  user's code needs extra include paths or a library, give them in
  `HARNESS_CXXFLAGS` by writing the command in `check/harness.txt` as
  `env HARNESS_CXXFLAGS=-I/abs/path bash original/cpp_harness/run.sh`.
- **Other compiled languages (Fortran):** keep the harness source and a small
  script that builds and runs it in `original/`, as `cpp_harness/run.sh`
  does, and name that script in `check/harness.txt`. Do not rely on a program
  you compiled by hand: `build/` may be deleted at any time.
- **Cannot run here:** the pipeline check needs the harness on this machine.
  Tell the user that only the fixed-sample check can be made, give them
  `check/case.yaml`, `check/input.c64`, `check/input.txt` and this section for
  the reference file, and stop after the `model` step.

## The checks

`check.py` runs five steps and stops at the first failure.

| Step | What it proves |
|---|---|
| `project` | No file other than yours was changed, and the plug-in and the check tool were built after your last change. |
| `reference` | `check/reference.c64` has the size of the fixed samples and was written after the case last changed. |
| `model` | `apply_sample()` alone, run on the host by `build/model_dump/model_dump`, gives the original's output on the fixed samples within `check/tolerances.yaml`. The fixed samples span 1e-8 to 1e3 sqrt(W) and include a tone, ramps through zero, noise, an impulse and exact zeros. |
| `describe` | cuRF loads the plug-in and lists the type as a receiver effect with every parameter of the case. |
| `iq` | The base pipeline runs twice with the same random seed, without and with the plug-in after thermal noise. The harness applies the original code to the first run's samples, and the result must equal the second run's samples. Then the noise power the plug-in reports is compared with the noise measured in the echo-free part of its output. |

What the checks cannot prove: that the conventions are right. The harness and
the port both apply the unit conversions you wrote, so a conversion that is
wrong in both the same way still passes. The checks prove that the plug-in
equals the original code as `call_original.py` calls it. This is why every
conversion goes in `call_original.py` and in the README, where the user
reviews it, and why intake answers come from the user and not from a guess.

The `iq` step uses the echo peak and noise RMS of `check/signal.yaml`. If the
plug-in leaves that signal unchanged, the step fails: choose levels or case
values at which the effect acts.

## When a step fails

| Message | What to do |
|---|---|
| `these files must not be edited and differ from the template` | Run the `new_project.py --repair` command the message gives, then make the change in one of your own files. |
| `these sources changed after the last build` | Run `build.py`, then `check.py`. |
| `WHERE TO LOOK` after a failed build | Open the file and line it names. If it names `src/parameters.def`, compare that line with the form in the file's comment. If it names `src/effect.hpp`: a `Constants` member that is not a plain number, or a function `apply_sample()` calls that is not marked `PLUGIN_MODEL_DEVICE inline` or does not exist on the GPU. |
| `check/harness.txt must hold one line` | Write the command that runs the original code there, for example `python3 original/harness.py`. |
| `check/reference.c64 does not exist` | Run the harness (step 4). |
| `check/case.yaml is newer than check/reference.c64` | Run the harness again. |
| `the original code returns the fixed samples unchanged` | The case values leave the effect inactive at every level from 1e-8 to 1e3 sqrt(W), or the harness does not call the effect. |
| `the port does not match the original code`, with `likely cause` | Fix the cause named. |
| `the port does not match ...` on a few samples only, by a whole quantization step | The port computes in float where the original computes in double. Compute in double (see "apply_sample()"). |
| `the port does not match ...`, no cause named | Compare the `worst sample` values by hand: apply the original's arithmetic to the input shown. Check each constant in `make_constants()` against the original. |
| `case names a parameter the model does not declare` | A name in `check/case.yaml` has no `PARAM(...)` line in `src/parameters.def`, or is spelled differently. |
| `... is outside its declared bounds` | Widen the minimum or maximum of that `PARAM(...)` line, or fix the case value. |
| `curf-run --describe failed` naming the SDK build | The SDK was rebuilt. Run `build.py` again. |
| `the plug-in did not run in the base pipeline` | Read the message under it. `effect setup failed` comes from `make_constants()`; `describe_output returned a negative or non-finite statistic` from `describe_output()`. |
| A build error saying a `__host__` function is called | `apply_sample()` or a function it calls uses something that does not exist on the GPU. Replace `std::min`, `std::max`, `std::clamp`, `std::abs` with `fmin`, `fmax`, `fabs`. |
| `the plug-in left the pipeline's signal unchanged` | Set `peak_sqrt_w` and `noise_rms_sqrt_w` in `check/signal.yaml` to the levels of intake row 8, or choose case values at which the effect acts. |
| `the harness ... failed on the pipeline's samples` | The harness must accept any number of pulses and samples, read from its layout file, not only those of `check/input.txt`. If the message says the program does not exist, `build/` was cleared: the harness must be a script in `original/` that builds the program when it is missing. |
| `the plug-in does not match the original code` in the `iq` step | A parameter reaches the plug-in differently from the case (name, unit), or `apply_sample()` depends on something other than its arguments. |
| `the plug-in reports an output noise power of ...` | `describe_output()` is wrong or missing a term. Use the formula from intake row 9; ask the user if there is none. Do not change the tolerance. |
| `STOP` | Stop editing and report to the user. |

## Project layout

```text
PROJECT/
  src/parameters.def        YOURS: the parameter list
  src/effect.hpp            YOURS: Constants and apply_sample
  src/model.cpp             YOURS: make_constants and describe_output
  original/call_original.py YOURS: the call into the original code
  original/                 YOURS: the original code and anything it needs
  original/cpp_harness/     for a C++ original: harness.cpp is YOURS
  check/case.yaml           YOURS: the parameter values the checks use
  check/signal.yaml         YOURS: the signal levels of the pipeline check
  check/harness.txt         YOURS: the command that runs the original code
  cmake/user_sources.cmake  YOURS: extra sources and libraries
  README.md                 YOURS: the hand-over record
  check/tolerances.yaml     the user's; never edit
  check/reference.c64       written by the harness; never edit
  check/input.c64, .txt     fixed
  plugin.json, CMakeLists.txt, cmake/track.cmake, tests/,
  src/model.hpp, src/effect_types.hpp, src/parameters.hpp,
  src/plugin_params.hpp, src/effect.cu, src/plugin.cpp, src/names.hpp,
  original/harness.py       fixed
  build/                    everything built or run; safe to delete
```
