<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Contributing

cuRF does not accept external code contributions. There is no contributor
sign-off requirement. Ideas, bug reports, and feature requests are welcome as
issues in the cuRF repository's public issue tracker; the maintainers
implement the changes.

## Internal development

These instructions are for maintainers.

1. Create or select a concise GitLab issue.
2. Assign it to yourself and the single current ancestor iteration.
3. Create `<username>/<issue>-slug` from `main`.
4. Open a draft merge request after the first coherent commit.
5. Add focused tests and run the broader regression suite before review. Merge
   request pipelines run dependency approval, lint, build, Processing and quick checks. Add the
   `ci::full` label or start the manual `full-*` jobs to run the full tier.
   `main` gets the full tier nightly and on tags ([tests/README.md](tests/README.md#a-quick-set)).
6. Include `Closes #<iid>` in the merge request description.
7. Add the Apache-2.0 SPDX header to new first-party files, as described in
   [AGENTS.md](AGENTS.md).

## Dependency approval

The `dependency-approval` job reports dependency changes by file against the merge
request diff base. It checks the container source lock and RAPIDS overrides, the
Core SDK dependency contract, literal CMake package declarations, and tracked
Python requirements, requirements locks, and `pyproject.toml` project, build, and group
requirements. A version bump for an approved package appears in the report. New packages,
including ones introduced through a checked lockfile, require a recorded approval.

1. Open a GitLab issue naming the package, its license, what needs it, and why the
   existing dependencies cannot meet that need. Get a maintainer's approval on the issue.
2. Update the dependency declarations and their locks. Add an entry to
   [the approval file](tools/dependency_approvals.toml), with a normalized package name,
   the issue number, and a reason. Keep the existing baseline frozen.

   ```toml
   [[approved]]
   ecosystem = "pypi"
   name = "example-package"
   issue = 123
   reason = "Required to build the documentation."
   ```

   Use `native` for container source pins and CMake packages. Use `pypi` for Python
   packages. Use lowercase names and hyphens for normalized Python package names.

3. Install `packaging` in your Python 3.11 or newer environment, stage any new
   dependency files, and run the same check locally. Set `TARGET_REF` to a local ref for your merge request target.

   ```bash
   python3 tools/check_dependencies.py --base "$(git merge-base "$TARGET_REF" HEAD)"
   ```

Use requirements filenames such as `requirements.txt`, `requirements-docs.in`, or
`test-requirements.lock`. Track any file referenced by a requirements include and use
the same naming convention for it. Use named PEP 508 requirements for direct URLs.

When present, the docs lock must pin and hash every entry. Its active pins must satisfy the direct
requirements for the check's Python environment. Shared source pins must agree across
the container source lock, Core SDK contract, and RAPIDS overrides.

The inventory covers CMake `find_package`, `find_dependency`, `FetchContent_Declare`,
and `ExternalProject_Add` calls with literal names. It excludes dynamically constructed
names, CPM and pkg-config calls, packages installed by the operating system or by
ad hoc CI commands, vendored sources, and transitive packages of unlocked requirements.

## Documentation

Use the [documentation style guide](docs/style-guide.md) for page placement and authoring.
Run `python3 tools/check_processing_docs.py --published` before review. The
[testing guide](tests/README.md) explains how to configure and select tests. See the
[Core qualification records](docs/explanation/core/index.md) for evidence
by capability.

## Developer targets

| Target | Command | Notes |
| --- | --- | --- |
| `curf-format-check` | `clang-format --dry-run --Werror` over the SDK sources (`.cpp`, `.hpp`, `.cu`, `.cuh`, `.c`, `.h` under `include/`, `src/`, `tools/` and `tests/`, the CCCL probe source and the build-metadata templates) | Fails on any formatting difference from the repository `.clang-format`. CUDA files are included. |
| `curf-auto-check` | `run-clang-tidy` with only `modernize-use-auto` and `readability-qualified-auto` over the clang-tidy source set | Created when both `clang-tidy` and `run-clang-tidy` are found. Needs `CMAKE_EXPORT_COMPILE_COMMANDS=ON`. |
| `curf-tidy-check` | `clang-tidy -p <build>`, one process per source on every core when `run-clang-tidy` is found and one process otherwise, over every production `.cpp` file (under `src/` and `tools/`), the C++ physics and conformance test support, and the SDK smoke loader | Needs `CMAKE_EXPORT_COMPILE_COMMANDS=ON` so `<build>/compile_commands.json` exists. Uses the repository `.clang-tidy`. CUDA files are not analyzed. |

`src/common/internal/` builds `curf_internal` (alias `cuRF::internal`), a static
library of helpers that several shipped plug-ins share: a device allocation
owner, a current-device scope, cuFFT status mapping, a JSON reader and writer,
the water geophysical model functions, epoch subtraction, kernel grid sizes and an
FP64 host FFT of any length.
Its headers are included as `<curf_internal/...>` and declare namespace
`curf::internal`. It is neither installed nor exported, so a plug-in built
against the installed SDK cannot use it; installed targets link it `PRIVATE`.

For named tests and the installed SDK fixture, see the [testing guide](tests/README.md).

## Source conventions

These rules bind every source file in this repository, shipped plug-ins and tests alike. A plug-in
outside the repository may follow them; nothing checks it.

### Registered type names

A stage or model type is registered as `curf.<plugin>.<name>`. Pass
`curf.<plugin>` as `PLUGIN_NAME` to `curf_add_plugin` and use lowercase
`snake_case` for `<name>`. A plug-in that registers several
types of one family adds one group level, `curf.<plugin>.<group>.<name>`; the simulation
plug-in uses the groups `scene`, `rcs`, `waveform`, `antenna`, `propagation`, `platform`,
`receiver`, `scattering`, `stage`, `sar` and `io`, and registers `curf.simulation.timeline`
without a group. The type name says which plug-in to load:
`curf.dsp_cfar.cfar` comes from `libcurf_dsp_cfar_plugin.so`.

Random-number namespaces are stable numeric keys of the generator. Keep published stream IDs
fixed when names change so a fixed seed produces the same draws.

### Identifiers

| Kind | Form | Example |
|---|---|---|
| Types, classes, structs, aliases | `PascalCase` | `SignalBlock`, `RunContext` |
| Functions, methods, variables, members | `snake_case`; members of classes with private state end in `_` | `device_view()`, `carrier_hz`, `stream_` |
| Constants (`constexpr` or `const` at namespace or class scope) | `kPascalCase`, with a unit suffix after an underscore | `kSpeedOfLight`, `kMaxTaperNbar`, `kCrossingStep_m` |
| Enumerators of `enum class` | `snake_case` | `StatusCode::invalid_argument` |
| Macros | `CURF_UPPER_CASE` | `CURF_CORE_EXPORT` |
| Files | `snake_case.hpp`, `.cpp`, `.cu`, `.cuh` | `sigma0_tables.cu` |

A physical quantity carries its unit as a suffix: `_m`, `_s`, `_ns`, `_hz`, `_rad`, `_deg`,
`_mps`, `_db`, `_w`, `_m2`. Code lives in namespace `curf` or one of its nested namespaces;
implementation details go in a `detail` namespace or an unnamed namespace.

### Plug-in layout

```text
src/simulator/plugins/<plugin>/
  CMakeLists.txt        curf_add_plugin(... PLUGIN_NAME curf.<plugin> ...)
  README.md             what the plug-in registers and where it is documented
  plugin_entry.cpp      the plug-in entry point and its registrations
  <concern>/            one directory per concern (sources and private headers),
                        or src/ when the plug-in has a single concern
  tools/                developer programs built with the plug-in
  LICENSE*              third-party licenses
```

A plug-in's version is the SDK version. Code shared by several plug-ins goes into a callable library (for example the signal sources under `src/signal/`), not into one plug-in that the others
reach into. The plug-in then holds only its stages and its entry point.

### Errors

Fallible native simulator and core calls use `curf::Status` at their documented
`noexcept` boundaries. The checked C API uses status codes, and its C++ wrappers
translate observed call failures into exceptions. Catch third-party exceptions where
the public interface requires a status. `Status` is `[[nodiscard]]`. Build a refusal with
the helpers of `<curf/core/status.hpp>` (`invalid`, `unsupported`, ...), not with a private copy,
and read schema values with the helpers of `<curf/simulator/config/params.hpp>`. Constants such as
$\pi$ and $c$ come from `<curf/core/constants.hpp>`.

### Comments and documentation

- Every file starts with the SPDX header (`SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA
  CORPORATION & AFFILIATES. All rights reserved.` and `SPDX-License-Identifier`), then a
  `/** @file @brief ... */` block saying what the file holds.
- Public declarations carry a `/** ... */` comment that states what the call does, its
  preconditions and its refusals; `//` comments inside functions explain why, not what. A
  field's short note follows it as `///<`, and members that share one comment sit between
  `/// @{` and `/// @}`, so the [generated API reference](docs/reference/api/index.md) shows them.
- A comment describes the code as it is. It cites published sources (author, year, equation) for
  physics and numbers, and the public documentation under `docs` for rules. It does not cite
  planning documents, decision or milestone numbers, reviews, dates or earlier implementations.
- American English.

### Formatting and checks

C++ and CUDA follow the repository's `.clang-format` (Google based, 100 columns) and
`.clang-tidy`; Python follows `ruff` with the settings in `pyproject.toml`. The build defines
`curf-format-check`, `curf-auto-check`, and `curf-tidy-check` ([developer targets](#developer-targets)).

### File size

A file holds one concern a reader can take in whole. As a guide, split a production file that
grows past about 1,500 lines and a test file past about 2,000, at a boundary of concern or of
behavior under test, never into numbered parts. The limit is a review guide, not a check; a
generated table or a single cohesive kernel may stay longer.

### Tests

A test is registered as `<component>.<unit>.<check>` (some have only `<component>.<check>`, such as `rng.host`) and carries the label `host` or `gpu`, plus
`slow` when it takes more than about two minutes. A test never reports success for a case it did
not run: a case that needs a missing input is reported as skipped. The
[testing guide](tests/README.md) describes the layout, the labels and the GPU resource lock.

## Core and SDK tests

See the [core](tests/core/CMakeLists.txt), [core layout](tests/core_layout/CMakeLists.txt),
[RNG](tests/rng/CMakeLists.txt), and [SDK smoke](tests/sdk_smoke/CMakeLists.txt)
CTest definitions. To see which tests your current build registers, run:

```bash
ctest --test-dir build/sdk -N -R '^(core|rng|sdk)\.'
```
