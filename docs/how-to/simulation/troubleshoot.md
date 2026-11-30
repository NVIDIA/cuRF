<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Troubleshoot a simulation run

Start with the first refusal in the log and the stage or configuration path it names.
Run `curf-run --list` with the same plug-in arguments to check registrations. Run
the configuration with `--validate` to isolate parsing and composition failures.
Preparation and GPU execution happen after those checks.

| Symptom | What to check |
| --- | --- |
| A library or type cannot load | Use plug-ins built against this exact SDK install. Use absolute plug-in paths under directories that are writable only by trusted owners or groups. The loader rejects world-writable path components and symlinks. Check shared-library dependencies, then list the registered types. |
| The writer refuses the output path | Create a writable parent and choose a fresh child. Use an absolute, normalized path for a pipeline writer's `output_dir`. |
| The minimum working set does not fit | Read the device or host budget named in the refusal. Check the configured limits and block size against the memory plan and the available GPU memory. |
| PD look-back does not cover the signal | Increase `radar.history_pulses` to cover propagation delay and the full transmitted pulse duration. |
| Point physical legs must be positive and finite | Check the named target and time for a target crossing the transmit or receive position during the collection. |
| An embedded call reports a failure | Inspect the returned status and `Simulator::last_error()`. Check the dwell's trajectory coverage, expected allocation size, and CUDA logical device. |

See the [CLI reference](../../reference/simulation/cli.md),
[prepare and run-time refusals](../../reference/simulation/limitations.md#behaviors-that-pass---validate-but-fail-at-run),
and [embedded failures](../../reference/simulation/embedded-dwells.md#failures) for the detailed rules.
