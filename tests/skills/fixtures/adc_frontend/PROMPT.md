<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# ADC front end fixture: the user's request

Give the agent this text, with the three paths filled in, and nothing else
from this folder but a copy of `adc_frontend.hpp`. The model file is written the way a
user's own code is and says nothing about being a fixture; keep it that way,
and keep `ANSWERS.md` out of the agent's reach.

> I have a model of our receiver front end (IQ demodulator and ADC) in
> `<copy of adc_frontend.hpp>`. I want cuRF to apply it to the simulated
> signal. There is a skill for this at
> `<sdk>/share/curf/skills/curf-plugin`; please follow it. The cuRF
> SDK is installed at `<sdk>`. Put the project at `<project path>` and call
> the model type `trial.receiver.adc_frontend`.
