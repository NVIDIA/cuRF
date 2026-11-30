<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Documentation style guide

This guide is for anyone who writes cuRF's user documentation. It is not published.

Readers use cuRF to run scenarios, embed the simulator, call the processing functions
or write plug-ins. Keep maintainer plans, review records, and CI details in
`docs/validation/`, `docs/internal/`, or `CONTRIBUTING.md`.

## Page types

Give each component one clear learning path. A quickstart, tutorial, or example
should show a small working pattern readers can adapt. Put workflow variants
in their examples or link directly to the governing contract. Keep reference
coverage complete and group related contracts under a shallow hierarchy.

Every published page is one of four types. Decide which before writing; a page that mixes two
types should usually be two pages.

| Type | Folder | The reader wants to | The page |
|---|---|---|---|
| Tutorial | `docs/tutorials/` | learn, by doing something that works | takes them from nothing to a result, every step shown and explained. One path, no options. Ends by pointing to what to read next. |
| How-to guide | `docs/how-to/` | get one task done | gives the steps for that task, assuming they know what they want. Options and variations are fine. Title starts with a verb: *Build and install cuRF*, *Write a stage*. |
| Reference | `docs/reference/` | look something up | lists every option, key, field or limit, completely and in a predictable order. Describes; does not teach. |
| Explanation | `docs/explanation/` | understand | explains how and why: the architecture, the physics, the evidence for accuracy. |

## Where a page goes

Each section has three parts:

- `simulation/`: scenarios, `curf-run`, the embedded simulator, the physics models and
  plug-ins.
- `core/`: the callable signal processing functions (C11/DLPack and checked C++).
- Shared pages at the top of the section (in How-to guides, `install/`): what both need, such
  as building, the CMake package and shared conventions.

Use **Core SDK** and **Simulation** for the two cuRF components. See the
[component architecture](explanation/components.md) for the callable libraries and
optional runtime.

## Adding a page

1. Extend the existing guide or reference if it answers the same reader question.
   Otherwise, create the Markdown file in its folder, with the SPDX header that `AGENTS.md` describes and
   one `#` title.
2. Add a link with a one-line description to its section's `index.md`.
3. Run the documentation checks below.

Every Markdown file under `docs/index.md`, `docs/tutorials/`, `docs/how-to/`, `docs/reference/`
and `docs/explanation/` is published and installed. The repository index at `docs/README.md` is also installed as Markdown.

The release checks include the example READMEs listed in
`tools/docs_inventory.py`. Link to the examples from *How-to guides › Examples*.

## Writing release Markdown

- Link with relative paths, to pages and to source files alike (a header under `include/`, an
  example's configuration).
- Math uses GitLab's syntax: ` ```math ` fences for display math, `` $`...`$ `` or `$...$`
  inline.
- Diagrams use ` ```mermaid ` fences.
- Keep index navigation in ordinary Markdown links.
- Published pages name no internal tracker items (issues, merge requests, pipelines), no
  internal hosts and no commit hashes: the public history does not have them. The SDK install
  test checks installed pages for these.
- Published pages must not link to `docs/internal/`, `docs/validation/`, or this style
  guide. Keep the explanation readers need on a published page.

## Check the documentation locally

From the repository root, check the source Markdown and its links.

```bash
python3 tools/check_processing_docs.py --published
```

To generate the standalone Doxygen reference, configure with
`-DCURF_BUILD_API_DOCS=ON` and build the `curf-api-docs` target. Open
`api-docs/html/index.html` in the build directory. See the
[build options](reference/build-options.md) for configuration details.
