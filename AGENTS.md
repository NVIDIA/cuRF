<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cuRF contributor instructions

## License headers

cuRF first-party code and documentation use Apache License 2.0. Add the following
SPDX header to new first-party files, using the applicable copyright year:

```cpp
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
```

Use the file format's comment syntax: `//` for C/C++/CUDA, `#` for Python, shell
and CMake, and an HTML comment for Markdown. Keep script shebangs first. Do not
insert comments into formats that do not support them, such as JSON.

Preserve existing copyright notices and applicable years when editing files.
Do not introduce proprietary license headers or conflicting boilerplate into
first-party files. Retain third-party license headers, copyright and attribution
notices; do not replace them with the first-party template. Keep required notices
in `LICENSE`, `NOTICE` and `third_party/notices/` intact.

## Documentation

Follow the [documentation style guide](docs/style-guide.md) when editing user-facing docs.

## Dependencies

Obtain maintainer approval before recording a new third-party dependency in the
approval file. Follow the
[dependency approval process](CONTRIBUTING.md#dependency-approval).

## auto

Use `auto` as the C++ Core Guidelines describe in
[ES.11](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines#Res-auto): to avoid
repeating a type that the initializer already names (casts, `new`, `std::make_unique`,
iterators), not to hide a type the reader needs. Qualify deduced pointers (`auto*`,
`const auto*`). clang-tidy's `modernize-use-auto` and `readability-qualified-auto` enforce this as
errors; run `cmake --build <build> --target curf-auto-check` on a build configured with
`-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`.
