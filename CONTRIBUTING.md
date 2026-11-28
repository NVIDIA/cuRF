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
   request pipelines run only the quick tier; add the `ci::full` label, or play
   the manual `full-*` jobs, to run every test. `main` gets the full tier
   nightly and on tags ([tests/README.md](tests/README.md#a-quick-set)).
6. Include `Closes #<iid>` in the merge request description.
7. Add the Apache-2.0 SPDX header to new first-party files, as described in
   [AGENTS.md](AGENTS.md).
