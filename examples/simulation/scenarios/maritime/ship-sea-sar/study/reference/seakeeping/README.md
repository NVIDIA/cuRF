<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Wave-follower reference outputs

Reference outputs of the linear wave-follower (a constant-velocity hull on explicit wave
components). The tests in `tests/ship_sea/test_seakeeping.py` compare
`curf.simulation.platform.seakeeping` with them. No value here comes from cuRF output.

The files have two origins:

- **The components and the Wigley files** are outputs of a host reference implementation whose
  generator script is not part of this repository.
- **The feeder files** are written by [`generate_feeder.py`](generate_feeder.py) with
  `steady_response` of [`../../ships.py`](../../ships.py), the study's FP64 NumPy evaluation of
  the same linear response, on the stored components. Before it writes, the script checks that
  `steady_response` reproduces the stored Wigley outputs (4.9e-14 relative).
  `generate_feeder.py --check` fails when a stored feeder file is not what the script writes.

The tests' own closed form, a third implementation, reproduces every file to about 1e-14 (the
`ship_sea.seakeeping.setup` group).

| File | Content |
|---|---|
| `provenance.json` | Hulls, seas (seeds, A_γ, H_s of the components), cases, versions, peak linear angles, sha256 of each file; `feeder_generator` describes the feeder files |
| `components_<sea>.csv` | 64 × 16 linear components per sea: amplitude_m, direction_deg, angular_frequency_rad_s, phase_rad (the `curf.ocean_surface.components` inputs) and the reference's k_x, k_y and complex coefficient |
| `irregular_<case>.csv` | 9 cases (Wigley full scale at 4.851 m/s and the feeder at 7 m/s, sea states 3 and 5, head and beam seas; the moored feeder in swell; heading 30°) at t = 0.0137 + k s, k = 0..299. Each row holds the linear heave, roll and pitch, their rates and the three forcings |
| `regular_wigley_model.csv` | Wigley model, Fn 0 and 0.3, head seas: heave/ζ_a and pitch/(kζ_a), amplitude and phase (exp(−iωt), positive lags), from a least-squares fit of the steady response |
| `regular_feeder.csv` | Feeder, 0 and 7 m/s, μ 0–180°: heave, roll and pitch, the same normalization |
| `generate_feeder.py` | Writes the feeder files and their `provenance.json` entries |

**Notes:**
- The Wigley modal sums ran on the GPU and agree with a NumPy evaluation to 3.5e-14 relative;
  the feeder's are NumPy.
- The feeder is the container feeder (`examples/simulation/assets/feeder/feeder.obj`) with the
  particulars of `../../ships.py` (`FEEDER`): waterline 86.03 m × 13.20 m from the z = 0 section,
  centered at mesh x = −0.01 m, draft 5.00 m, center of gravity 0.81 m below the waterline,
  natural periods 5.33 s, 9.77 s and 4.62 s (heave, roll, pitch).
- The peak linear roll or pitch of the feeder is 13.6° in the sea-state-5 beam sea
  (`provenance.json`, `peak_linear_angle_deg_0_300s_at_0p05s`): the response is the linear
  model's, with no limit on the angle.
