<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Agent skills

Skills for coding agents that work with the cuRF SDK. Each folder holds a
`SKILL.md` with the instructions, and the scripts and templates those
instructions use. They are plain files: any agent that can read a file and
run a command can follow them. The SDK installs this directory as
`<install-prefix>/share/curf/skills/`.

To use one, point the agent at the folder, or copy or link the folder into
the place the agent loads skills from (for Claude Code,
`.claude/skills/` of a project or of the home directory).

| Skill | Use it to |
|---|---|
| [`curf-plugin`](curf-plugin/SKILL.md) | Turn a user's existing scatterer, clutter or target model, or their per-sample receiver or hardware effect (Python, MATLAB, C++, CUDA), into a cuRF plug-in, built against the installed SDK and checked numerically against the original code. |

Agents: read the `SKILL.md` of the skill that matches the request before
doing anything else, and follow its steps in order.
