<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Clutter patch fixture: the user's request

Give the agent this text, with the three paths filled in, and nothing else
from this folder but a copy of `clutter_patch.py`. The model file is written the way a
user's own code is and says nothing about being a fixture; keep it that way,
and keep `ANSWERS.md` out of the agent's reach.

> I have a ground clutter model in `<copy of clutter_patch.py>`. I want to
> use it in cuRF. There is a skill for this at
> `<sdk>/share/curf/skills/curf-plugin`; please follow it. The cuRF
> SDK is installed at `<sdk>`. Put the project at `<project path>` and call
> the model type `trial.scattering.clutter_patch`.
