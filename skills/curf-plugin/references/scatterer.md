<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Scatterer track reference

Contents: [What the plug-in is](#what-the-plug-in-is),
[What cannot be done](#what-cannot-be-done), [Intake](#intake),
[Conventions](#conventions), [Porting](#porting), [Kernel track](#kernel-track),
[Reference file from other languages](#reference-file-from-other-languages),
[The checks](#the-checks), [When a step fails](#when-a-step-fails),
[Project layout](#project-layout).

## What the plug-in is

The plug-in registers one model type that implements cuRF's
`IScatteringMechanism` interface, version 1.1. A pipeline binds it in the
`mechanism` list of a `curf.simulation.stage.scatter` stage. For every
block of pulses the stage calls the plug-in, which calls the model's
`generate()` function on the host CPU and uploads the result to the GPU. The
scatter stage then applies the antennas and propagation, and the synthesize
stage turns the scatterers into the received signal.

On the host track the model is plain C++ in `src/model.cpp`. It does not
include cuRF or CUDA, so it can be compiled and tested alone. On the kernel
track the model is `src/model.cu`: `generate()` launches the user's CUDA
kernel, which fills the scatterers in GPU memory, and a kernel of the template
copies them on. It includes CUDA but not cuRF.

Your files are listed by `new_project.py` and under "Project layout". You
write each one whole. The others are fixed, and the scripts refuse a project
in which one was changed.

## What cannot be done

| The user wants | Why not | What to tell the user |
|---|---|---|
| A new waveform, antenna pattern, propagation loss or processing step | Those are other interfaces; this skill does not cover them. | The SDK's model author guide covers them. |
| A receiver, ADC or hardware effect | That is the `receiver-sample` track of this skill. | Use that track and `references/receiver.md`. |
| Different reflection for HH and VV, or a full scattering matrix | The template emits one scalar amplitude per scatterer. The scatter stage accepts scalar and diagonal amplitudes only, and never a symmetric or full matrix. | Use one polarization, or write the mechanism by hand for the diagonal form. |
| Reflection that varies with frequency inside the bandwidth | The scatter stage accepts no frequency-dependent amplitude from a mechanism. | Use the value at the carrier frequency. |
| Truth output (ground-truth target records) | The template provides none. A pipeline whose only mechanism is this plug-in must set `execution.truth_enabled: false`. | The scatterers themselves are correct; only the truth records are missing. |
| Changing scatterers between collections without restarting (re-arm) | The template does not implement it. | Start a new run. |
| A model that needs the receiver position (bistatic geometry) or the carrier frequency | `generate()` receives the transmitter's time, position and velocity only. | Pass the value as a parameter if it is constant; otherwise not available yet. |
| More scatterers than fit in host memory, or a model too slow on one CPU core (host track) | The model runs on the host for every block. | Use the kernel track if the user has, or will write, a CUDA kernel. This skill does not write kernels. |
| A scatterer count that only the kernel can work out (kernel track) | cuRF needs the count on the host before the kernel runs. | Compute the count on the host, or emit a fixed count with zero amplitude for unused scatterers. |

## Intake

Fill in every row before creating the project. In the Source column write the line
of the user's code that states the answer (file and line number), or `ASK`. An
answer you worked out, assumed or find likely is `ASK`: put it to the user as a
question, with your guess if you have one. Do not start step 3 while a row says
`ASK` and the user has not answered it.

| # | Question | Answer | Source |
|---|---|---|---|
| 1 | Language of the original code, and the function that produces the scatterers | | |
| 2 | Can the original run on this machine? (If not, the user must supply `check/reference.csv`.) | | |
| 3 | Inputs of that function: name, meaning, unit, typical value | | |
| 4 | Outputs per scatterer: position? velocity? reflection strength? phase? | | |
| 5 | Position frame: where is the origin, which way do x, y, z point, what unit | | |
| 6 | Is the frame fixed to the ground (scene) or does it move with the radar platform | | |
| 7 | Reflection strength: RCS in m^2, RCS in dBsm, amplitude in sqrt(m^2), or reflectivity per area (then: what area) | | |
| 8 | Does anything change from pulse to pulse? Positions (motion), amplitudes, the number of scatterers | | |
| 9 | Random numbers: which generator, how seeded, drawn once or per pulse | | |
| 10 | Largest number of scatterers the user expects in one run | | |
| 11 | Tables or data files the model reads | | |
| 12 | Is the original a CUDA kernel? (Then: its arguments, what it writes and where, and how the number of scatterers is known before it runs.) | | |
| 13 | Does reflection depend on polarization, frequency, or the receiver position? (If yes: see "What cannot be done".) | | |

From rows 3 and 11, list the parameters to expose: every scalar input the user
may want to change from a pipeline file, each with a unit and bounds, and each
data file as a text parameter holding its path. Constants inside the model
stay constants. Show the list to the user.

## Conventions

These are fixed by cuRF. The harness and `generate()` must both produce
exactly this.

- **Frame:** the scene frame, a right-handed Cartesian frame in meters whose
  origin is the scene origin. The base pipeline's radar starts at the origin
  and moves along +y at 30 m/s. `Transmission::position_m` is in the same frame.
- **Time:** `Transmission::time_s` is seconds after `Block::epoch_gps_ns`,
  which is GPS time in nanoseconds. Absolute time is the sum.
- **Position:** where the scatterer is at the transmission's time.
- **Velocity:** scene-frame velocity in m/s at that time. Over one pulse
  cuRF moves the scatterer along this velocity, so it must agree with how
  the position changes from one transmission to the next.
- **Amplitude:** complex, in sqrt(m^2). Its squared magnitude is the RCS in
  m^2: for RCS sigma and phase phi it is `sqrt(sigma) * (cos(phi) + i sin(phi))`.
  From dBsm: `sigma = 10^(dBsm / 10)`. Do not include range, antenna gain,
  transmit power or the two-way propagation phase: cuRF applies those.
- **Count:** the same number of scatterers for every transmission of a block,
  and scatterer `i` is the same physical scatterer in all of them. It may
  differ between blocks. It must never exceed `max_scatterers`.
- **Forbidden values:** nothing may be NaN or infinite, and no scatterer may
  sit exactly at the transmitter position.

## Porting

### Parameters

`src/parameters.def` holds one line per parameter and nothing else but
comments:

```text
PARAM(real, patch_width_m, length, "Width of the clutter patch, m.", 100.0, 0.0, 1.0e5)
PARAM(integer, cell_count, none, "Cells across the patch.", 32, 1, 4096)
PARAM(text, table_path, none, "Path of the reflectivity table (CSV).", "", 0, 0)
```

The fields are kind, name, dimension, description, default, minimum, maximum.
The comment at the top of the file explains each. The model reads a value as
`parameters.patch_width_m`. The names must be exactly the names used in
`check/case.yaml`. `seed` and `max_scatterers` exist already; do not list
them.

### State

`src/state.hpp` defines `struct State` in `namespace plugin_model`. Put
anything computed or loaded once in it and fill it in `make_state()` in the
model source. Leave it empty if the model needs none. Throw
`std::runtime_error("message")` from `make_state()` if a file cannot be read;
the run then stops with that message.

### generate()

`src/model.cpp` includes `model.hpp` and any standard headers it needs, and
defines `make_state()` and `generate()` in `namespace plugin_model`:

```cpp
std::size_t generate(const Parameters& parameters, const State& state, std::uint64_t seed,
                     const Block& block, const Output& out);
```

1. Work out how many scatterers one transmission has. If that is more than
   `out.capacity`, return the number without writing anything.
2. For every transmission `t` and scatterer `i`, fill
   `out.rows[t * out.capacity + i]`: `position_m`, `velocity_m_s`, `amplitude`.
3. Return the number of scatterers per transmission.

Rules:

- A static scene writes the same values for every `t`. Still write every row.
- Use absolute time, never the row number `t`: a later block may contain a
  transmission of the block before it, at a different row. The placeholder
  model shows how (`block_offset_s`).
- Draw every random number from `seed`. If scatterer `i` should keep its
  value in every block, derive it from `seed` and `i`, as the placeholder does
  with `splitmix64(seed + i)`.
- If the original draws its random numbers from a library generator (NumPy,
  MATLAB), there are two ways, and the choice is the user's. Reproducing the
  generator in C++ keeps the exact comparison, but it is a large port of its
  own and ties the plug-in to that library version's random stream. The
  usual way is the statistical comparison: ask the user to set
  `comparison: statistical` in `check/tolerances.yaml` and to list in
  `random_quantities` what the model draws at random (`position`, `velocity`,
  `magnitude`, `phase`). Tell them which ones you found in the code. Only
  those are compared by distribution; the rest must still match scatterer by
  scatterer. Use a case with at least 100 scatterers. Do not change that file
  yourself.
- Keep the arithmetic in `double`.
- Do not print, write files, or keep data in global variables. Do not read
  anything in `check/`: the model is also run on a second case that is not
  in the project.

### Existing C++ or CUDA code

Do not rewrite it. In `cmake/user_sources.cmake` add its source files to
`PLUGIN_MODEL_SOURCES`, its header directories to
`PLUGIN_MODEL_INCLUDE_DIRECTORIES`, and a prebuilt library, by absolute path,
to `PLUGIN_MODEL_LINK_LIBRARIES`. `generate()` then calls it and copies its
output into `out.rows`, converting units and frames. The code must compile
with GCC 13 as C++20. On the host track, code that needs a CUDA kernel of its
own cannot be used; that is the kernel track.

## Kernel track

Everything above applies, with `src/model.cu` in place of `src/model.cpp`. The
differences:

- `generate()` has three more arguments and runs no arithmetic on the
  scatterers itself:

  ```cpp
  std::size_t generate(const Parameters& parameters, const State& state, std::uint64_t seed,
                       const Block& block, const Transmission* device_transmissions,
                       const Output& out, cudaStream_t stream);
  ```

  `block` is host memory; use it to work out the count and the kernel's
  arguments. `device_transmissions` and `out.rows` are GPU memory: only a
  kernel may read or write them.
- Launch every kernel on `stream`, then return the count at once. Never wait:
  no `cudaStreamSynchronize`, `cudaDeviceSynchronize` or blocking
  `cudaMemcpy` in `generate()`.
- After each launch, check `cudaGetLastError()` and throw
  `std::runtime_error(cudaGetErrorString(error))` if it is not `cudaSuccess`,
  as the placeholder does.
- Pass values to a kernel in a struct of plain numbers (the placeholder's
  `LineArguments`). `Parameters` holds `std::string` for text parameters and
  cannot go to a kernel.
- The kernel must write every row `out.rows[t * out.capacity + i]` for
  `t < block.transmission_count` and `i < count`. A row left unwritten is
  caught as "not finite".
- The user's kernel usually writes its own layout (for example separate
  x, y, z arrays, or RCS in dBsm). Do not change it. Either give it pointers
  into a buffer in `State` and add a second, small kernel of your own in
  `src/model.cu` that converts that buffer into `out.rows`, or, if its
  output type can be a template or macro argument, write `out.rows`
  directly.
- Device memory the model needs for the whole run (tables, the user kernel's
  own output buffer) is allocated in `make_state()` with `cudaMalloc`, filled
  there with `cudaMemcpy`, kept as a pointer in `State`, and freed in
  `destroy_state()`. `make_state()` is the one place where a blocking copy is
  allowed.
- The model alone is checked on the GPU: `build/model_dump/model_dump` runs
  the same `generate()`.

## Reference file from other languages

`check/reference.csv` must be written by the original code. Its first line is

```text
transmission,scatterer,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s,amplitude_re,amplitude_im
```

followed by one line per transmission and scatterer: all scatterers of
transmission 0 (numbered from 0), then all of transmission 1, and so on.
Write numbers with 17 significant digits (`%.17g`).

The transmissions to evaluate are the rows of a transmissions file, in order
(the first row is transmission 0). Its columns are
`epoch_gps_ns,time_s,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s`: the block epoch, the
transmission's time after it, and the transmitter's position and velocity.
The parameter values come from a case file, one `name: value` per line.

The harness is any program that takes three arguments,
`<case.yaml> <transmissions.csv> <out.csv>`, runs the original code and writes
that file. Put the command that runs it in `check/harness.txt`, on one line;
`check.py` runs it from the project directory, on `check/case.yaml` and on a
second case of its own. Run it once by hand on `check/case.yaml` and
`check/transmissions.csv` to write `check/reference.csv`.

- **Python:** the template's `original/harness.py` is that program. You only
  write `original/call_original.py`.
- **MATLAB or another language on this machine:** write a script in
  `original/` that takes the three arguments, and delete `harness.py` and
  `call_original.py`.
- **C++:** the template has a ready harness in `original/cpp_harness/`. Do
  these four things and nothing else:
  1. Copy the user's code into `original/`.
  2. Write `original/cpp_harness/harness.cpp` whole, from the example in it:
     include the user's header, read the parameters from the case, call the
     original code, and convert its output. The example returns the scatterers of one transmission.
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
- **Cannot run here:** the second case needs the harness on this machine.
  Tell the user so, give them `check/case.yaml`, `check/transmissions.csv`
  and this section for the reference file, and stop after showing that the
  model matches on that one case by hand.

## The checks

`check.py` runs five steps and stops at the first failure.

| Step | What it proves |
|---|---|
| `project` | No file other than yours was changed, and the plug-in and the check tool were built after your last change. |
| `reference` | `check/reference.csv` is well formed and was written after the case last changed. |
| `model` | `generate()` alone, run by `build/model_dump/model_dump`, gives the reference's positions, velocities and amplitudes within `check/tolerances.yaml`. Then the same on a second case that is not in the project: another seed and every real value moved by 0.3 %, with the original run through the harness. A model that reads or repeats the reference, or fixes a value the case gives, fails here. |
| `describe` | cuRF loads the plug-in and lists the type with every parameter of the case. |
| `iq` | The plug-in runs in the base pipeline, and the raw received signal equals that of cuRF's own point mechanism given the reference scatterers. This proves the parameters, times and positions reach the model unchanged inside a run. |

What the checks cannot prove: that the conventions are right. The harness and
the port both apply the unit and frame conversions you wrote, so a conversion
that is wrong in both the same way still passes. The checks prove that the
plug-in equals the original code as `call_original.py` calls it. This is why
every conversion goes in `call_original.py` and in the README, where the user
reviews it, and why intake answers come from the user and not from a guess.

The `iq` comparison needs each scatterer to move in a straight line at its
stated velocity with a constant amplitude during the 1.55 ms block. If the
model does otherwise, the step still runs the plug-in but reports
`IQ comparison not applicable` with the reason.

## When a step fails

| Message | What to do |
|---|---|
| `these files must not be edited and differ from the template` | Run the `new_project.py --repair` command the message gives, then make the change in one of your own files. |
| `these sources changed after the last build` | Run `build.py`, then `check.py`. |
| `WHERE TO LOOK` after a failed build | Open the file and line it names. If it names `src/parameters.def`, compare that line with the form in the file's comment. |
| `matches the original code on check/case.yaml but not on a second case` | The model does not work its output out from its inputs: it reads or repeats the reference, has a case value written into it, or ignores a parameter. Find which parameter the model does not use. |
| `the second case could not be run` | The harness must take three arguments (see "Reference file from other languages"), and the model must not depend on the directory it runs in. |
| `check/harness.txt must hold one line` | Write the command that runs the original code there, for example `python3 original/harness.py`. |
| `check/reference.csv does not exist` | Run the harness (step 4). |
| `check/case.yaml is newer than check/reference.csv` | Run the harness again. |
| `the model does not match the original code`, with `likely cause` | Fix the cause named. Check the conversions in the model against those in `call_original.py` and the intake table. |
| `the model does not match ...`, no cause named | Compare the `worst row` values by hand. Print intermediate values from the original and compare with a debugger or a temporary test program; remove any printing before the next check. |
| `the reference has N scatterers ... and the port M` | The count logic differs; check loop bounds and rounding. |
| `random_quantities must list the quantities the model draws at random` | Ask the user to fill in `random_quantities` in `check/tolerances.yaml`. |
| `these quantities are not random and must match scatterer by scatterer` | A quantity the user did not list as random differs: fix the port, or, if the model does draw it at random, ask the user to list it. |
| `case names a parameter the model does not declare` | A name in `check/case.yaml` has no `PARAM(...)` line in `src/parameters.def`, or is spelled differently. |
| `... is outside its declared bounds` | Widen the minimum or maximum of that `PARAM(...)` line, or fix the case value. |
| `curf-run --describe failed` naming the SDK build | The SDK was rebuilt. Run `build.py` again. |
| `the plug-in did not run in the base pipeline` with `raise max_scatterers` | Raise `max_scatterers` in `check/case.yaml` and rerun the harness. |
| `... a position or velocity that is not finite`, `... an amplitude that is not finite` | `generate()` left a row unwritten or divided by zero for that row. |
| `... a scatterer at the transmit antenna position` | The case puts a scatterer on the radar; with `follow_platform`-style models check the offset is not zero. |
| `the raw IQ is all zero` | Every amplitude in the case is zero. |
| `the case puts a scatterer N m from the radar` | Change case values so scatterers are within 5 km of the origin. |
| `raw IQ differs ... although the model alone matches` | A parameter reaches the plug-in differently from the case (name, unit), or `generate()` depends on the row number or on something other than its arguments. |
| `... left a row unwritten` in a run, or `port.csv holds a value that is not finite` (kernel track) | The kernel did not write every row: check its index arithmetic against `t * out.capacity + i` and its thread count. |
| `STOP` | Stop editing and report to the user. |

## Project layout

```text
PROJECT/
  src/parameters.def        YOURS: the parameter list
  src/state.hpp             YOURS: data worked out once
  src/model.cpp or .cu      YOURS: the model
  original/call_original.py YOURS: the call into the original code
  original/                 YOURS: the original code and anything it needs
  original/cpp_harness/     for a C++ original: harness.cpp is YOURS
  check/case.yaml           YOURS: the parameter values the checks use
  check/harness.txt         YOURS: the command that runs the original code
  cmake/user_sources.cmake  YOURS: extra sources and libraries
  README.md                 YOURS: the hand-over record
  check/tolerances.yaml     the user's; never edit
  check/reference.csv       written by the harness; never edit
  check/transmissions.csv   fixed
  plugin.json, CMakeLists.txt, cmake/track.cmake, tests/,
  src/model.hpp, src/model_types.hpp, src/parameters.hpp,
  src/plugin_params.hpp, src/mechanism.*, src/plugin.cpp, src/names.hpp,
  original/harness.py       fixed
  build/                    everything built or run; safe to delete
```
