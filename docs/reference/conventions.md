<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Conventions shared by both components

Pass physical quantities in SI units unless the API specifies another unit. Names
such as `range_m`, `time_s`, and `frequency_hz` identify the unit. Check the
operation's documented coordinate frame and origin before combining geometry.
Geodetic and Earth-fixed coordinates use the WGS84 ellipsoid where specified.

## FMCW interfaces

| Convention | Simulation | Core SDK |
| --- | --- | --- |
| Dechirp product | `TX * conj(RX)` | `RX * conj(reference)` |
| Receding target in monostatic slow time | Positive Doppler under the simulator convention | Negative Doppler |
| Velocity mapping | `v = c * f_D / (2 * f_eff)` | `v = -c * f_D / (2 * f_c)` |

Conjugate simulated dechirped IQ before using it in a Core workflow that
assumes `RX * conj(reference)`. Use `curf::signal::conjugate` from the
[conditioning API](core/windows-and-conditioning.md). Carry the sample
timings and coordinate axes with the data.

| Boundary | Simulation runtime | Core SDK |
| --- | --- | --- |
| Representation | Native record layouts and `TensorView` | DLPack descriptors with operation-specific shape and stride rules |
| Storage | Runtime-owned outputs and leases, or caller storage where documented | Caller-owned input, output, and workspace |
| Readiness | Runtime completion and lease rules | Caller orders the work on CUDA streams and retains storage through completion |

For native record layouts, timing, and phase, see [Simulation conventions](simulation/conventions.md).
For caller-owned tensors, see the [Core tensor reference](core/tensors.md).
The [FMCW Core reference](core/fmcw-generation.md) defines its fixed dechirp convention and physical axes.
