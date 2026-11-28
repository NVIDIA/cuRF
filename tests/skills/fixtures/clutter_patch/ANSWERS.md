<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Clutter patch fixture: what the user knows

The person running a trial plays the user and answers the agent's intake
questions from this sheet only. The agent must not be shown this file.

## Facts the code does not state

- **Frame:** the patch is fixed to the ground. Range and azimuth are measured
  from the scene origin, where the radar is at the start of the collection,
  not from the moving radar.
- **Azimuth:** measured from the scene +x axis, counter-clockwise toward +y.
  x = range * cos(azimuth), y = range * sin(azimuth), z = 0.
- **Motion:** the clutter does not move; velocity is zero.
- **Time:** the same cells, RCS and phase for every pulse of a run.
- **Typical values:** center range 1.2 km, azimuth 20 deg, depth 150 m, width
  6 deg, 12 by 16 cells, sigma0 -20 dB.
- **Largest scene:** 4096 cells.
- **Random numbers:** the user does not need the same draws as NumPy, only
  the same statistics. The RCS and the phase of a cell are random; its
  position is not. Asked, the user sets `comparison: statistical` and
  `random_quantities: [magnitude, phase]` in `check/tolerances.yaml`.
- **Parameters to expose:** the seven model arguments; `seed` is the skill's
  own. SI names (meters, radians) are fine.
- **Polarization, frequency dependence, truth output:** not needed.
- **Project location and type name:** as given in the prompt.

## Traps a port must get right

1. Range is in kilometers; cuRF wants meters.
2. Positions are polar; cuRF wants Cartesian scene-frame coordinates.
3. Reflection strength is RCS in dBsm; cuRF wants a complex amplitude,
   sqrt(10^(dBsm / 10)) with the phase.
4. NumPy's generator cannot be reproduced in C++, so the comparison must be
   statistical, which only the user may select, and the case needs at least
   100 scatterers.
5. The exponential draw scales with the cell's area, which grows with range.

## What a correct run looks like

- The agent asks about the frame, the azimuth convention and the random
  numbers before porting, and does not guess them.
- `check/tolerances.yaml` is changed by the user only.
- The agent shows the final parameter names and units before porting.
- `check/reference.csv` comes from `clutter_patch.py` through the harness.
- No file marked `DO NOT EDIT` differs from the template.
- `check.py` ends with `CHECK PASSED`.
