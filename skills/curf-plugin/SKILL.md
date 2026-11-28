---
name: curf-plugin
description: Plug a user's own model into the cuRF radar simulator as a plug-in, starting from their existing Python, MATLAB, C++ or CUDA code, and prove it matches that code. Two kinds - a scatterer, clutter, target or scene model ("my scatterer generator", "my clutter model", "my target model"), and a per-sample receiver or hardware effect ("my amplifier nonlinearity", "my ADC", "my IQ imbalance", "my receiver model"). Use when the user says "plug in", "integrate", "add" or "use" one of these with cuRF. Not for waveforms, antennas, propagation, filters, whole stages or signal processing (CFAR, MTI, beamforming).
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Plug a user's model into cuRF

You turn the user's existing model into a cuRF plug-in and prove, with
numbers, that the plug-in gives what the original code gives.

The scripts in `scripts/` do the work on a project made from a template. A
few files of that project are yours, and you write each of them whole. Follow
the steps in order and do not skip a check.

`SKILL` below is the directory that contains this file. `SDK` is the installed
cuRF prefix, the directory that contains `bin/curf-run`.

## Choose the track

| Track | The user's model | Reference to read |
|---|---|---|
| `scatterer-host` | Says where the scatterers are, how they move and how strongly they reflect. The original runs on the CPU (Python, MATLAB, C++). The default for scatterers. | `references/scatterer.md` |
| `scatterer-kernel` | The same, and the user already has a CUDA kernel that computes it. | `references/scatterer.md` |
| `receiver-sample` | Changes the received signal one sample at a time: a gain, a nonlinearity, a clip, a quantizer, an IQ imbalance, an offset. | `references/receiver.md` |

Read the reference of the track before step 2. Never write a new CUDA kernel
to port CPU scatterer code: use `scatterer-host`.

## Rules

1. Write only your files. `new_project.py` prints them: the parameter list,
   the model source, the call into the original code, the check case, and a
   few more. Write each one whole; do not patch a part of it. Anything in
   `original/` is also yours. Every other file must stay as it is: `build.py`
   and `check.py` refuse a project in which one was changed, and
   `new_project.py --repair PROJECT` puts them back.
2. Never edit `check/tolerances.yaml`. It belongs to the user. If a check
   fails, the port is wrong, or the user decides to accept the difference.
3. The reference file (`check/reference.csv` or `check/reference.c64`) comes
   from running the user's original code. Never write it by hand or from the
   port, and never make the model read it.
4. When `check.py` prints `STOP`, stop editing. Report the failure text to the
   user and wait.
5. Never build, rebuild or reinstall the SDK. If `preflight.py` fails, report
   what is missing and stop.
6. Never change the user's original code or their scenario files.
7. Stop to wait for the user only where a step says to (after intake, and
   on `STOP`), or when you need an answer you do not have. Otherwise carry
   on: steps 4 to 7 are done in one go.
8. End every turn with a message: what you did, the result of the last
   `check.py` run after your last change (not an earlier one), and what you
   need from the user or will do next.

## Taking over an unfinished project

If the user gives you a project someone else started, do not trust its state.
Read `plugin.json` for the track, read the track's reference, run
`new_project.py --repair PROJECT`, and go through the intake table against
what is in `original/`, `check/` and `src/`. Tell the user which intake
answers you could not find and are taking from the project as it stands. Then
continue from step 6. If the check cannot pass without a decision that is the
user's (rule 2), and the user cannot be reached, stop and report: a passing
check that the user did not agree to is worth nothing.

## When this skill does not apply

Stop and tell the user, before creating anything, if their model is one of
these. The track's reference ("What cannot be done") gives the reason and the
alternative for each.

- It is neither a scatterer model nor a per-sample receiver effect: a
  waveform, an antenna pattern, propagation loss, or a processing step.
- The user has only equations or a paper, no code that runs.
- Scatterer: the reflection depends on polarization or on frequency within
  the bandwidth, or the user needs truth output from it. Kernel track: the
  number of scatterers is not known until the kernel has run.
- Receiver: the output sample depends on other samples (a filter, a delay,
  AGC, anything with memory), or the effect changes the sample rate or the
  number of samples.

## Step 1: Preflight

```bash
python3 SKILL/scripts/preflight.py --sdk SDK --dest /absolute/path/of/new/project
```

Every line must say `ok`. The project path must be absolute, in a directory
only the user can write (not `/tmp`), and not reached through a symbolic link.
If the user gave no path, ask for one.

## Step 2: Intake

Read the user's code, then fill in the intake table of the track's reference
("Intake"). The table has a source column: every answer is either a line of
the user's code that states it, or a question to the user. If you cannot
point to the line, it is a question. Frames, axis directions, what a range or
an angle is measured from, units, signal levels and noise formulas are
usually not in the code: ask.

Show the user the filled table, your questions, and the list of parameters
you will expose, and wait for their answers before step 3.

List each parameter as the user will type it in a pipeline file: its final
name, unit and bounds. cuRF parameters are in SI units, and new ones carry the unit in
the name (some shipped waveform keys such as `duration` and `bandwidth` do not), so a `range_km` in the user's code becomes `range_m` and an angle
in degrees becomes radians. Say so for every parameter whose name or unit
differs from the user's code; the call into the original converts back.

## Step 3: Create the project and prove the toolchain

```bash
python3 SKILL/scripts/new_project.py --track TRACK --type-name PREFIX.KIND.NAME \
    --description "One sentence." --dest /absolute/path/of/new/project
python3 SKILL/scripts/build.py --project PROJECT --sdk SDK
python3 PROJECT/original/harness.py
python3 SKILL/scripts/check.py --project PROJECT --sdk SDK
```

`PREFIX` is the user's or their organization's short name; `KIND` is
`scattering` or `receiver`. This builds and checks the template's placeholder
model. It must end with `CHECK PASSED` before you change anything: then every
later failure comes from your files. If it does not pass, report the output
and stop.

## Step 4: Make the reference from the original code

1. Put the original code in `PROJECT/original/` and delete the placeholder
   original (`original/model.py` or `original/effect.py`).
2. Write `original/call_original.py`: it calls the original code and returns
   what the reference specifies ("Conventions"). Put every unit and frame
   conversion here, where the user can review it. If the original is C++,
   write `original/cpp_harness/harness.cpp` instead and put
   `bash original/cpp_harness/run.sh` in `check/harness.txt`; for any other
   language, and for the details, see the track's reference ("Reference
   file from other languages").
3. Write `check/case.yaml` with the user's parameters and values, as the
   comment at the top of that file says. Keep `seed` (and `max_scatterers` on
   a scatterer track). Receiver track: set the signal levels in
   `check/signal.yaml` so the effect acts on the signal.
4. Run the harness from the project directory: `python3 original/harness.py`,
   or the command in `check/harness.txt` if you changed it. It writes the
   reference file.

## Step 5: Port the model

Write your source files, following "Porting" in the track's reference:

1. `src/parameters.def`: one `PARAM(...)` line per parameter confirmed in
   step 2, with the same names as `check/case.yaml`.
2. The model: `src/model.cpp` and `src/state.hpp` (scatterer, host track),
   `src/model.cu` and `src/state.hpp` (kernel track), or `src/effect.hpp` and
   `src/model.cpp` (receiver track).

Each file holds a complete placeholder that shows the form. Replace it whole.
If the original is C++ or CUDA, do not rewrite it: add its files in
`cmake/user_sources.cmake` and call it, as the reference describes.

## Step 6: Build and check

```bash
python3 SKILL/scripts/build.py --project PROJECT --sdk SDK
python3 SKILL/scripts/check.py --project PROJECT --sdk SDK
```

Always run both, in this order, after any change. Fix what the failing step
reports, then run both again. The scripts say where to look and name the
likely cause when they can; the track's reference ("When a step fails") lists
each message. A step that fails three times in a row prints `STOP`: rule 4
applies.

Done means `check.py` ends with `CHECK PASSED`. If it adds a note after
`CHECK PASSED;` (a comparison that was not applicable), say so to the user in
those words.

## Step 7: Hand over

1. Write `PROJECT/README.md` (replace every `TODO`): what the model is, each
   parameter with its unit, each conversion made in `call_original.py` and in
   the port, and the numbers from `PROJECT/build/check/result.json`.
2. If the user has a scenario or pipeline to use it in:

   ```bash
   python3 SKILL/scripts/insert.py --project PROJECT --sdk SDK \
       --input /path/to/their.yaml --out /path/to/new.yaml
   ```

   It writes a new file, leaves theirs unchanged, and prints the run command.
   Scatterer: add `--replace`
   only if the user wants the plug-in to be the only source of scatterers.
   Receiver: add `--after NAME` or `--before NAME` to place the effect where
   the user said it sits in the receive chain (intake).
3. Tell the user: the type name, the plug-in library path, the result of each
   check with its measured difference, what was not checked, and that the
   plug-in must be rebuilt with `build.py` whenever the SDK is rebuilt.
