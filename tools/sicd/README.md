<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SICD interoperability qualification

See [SICD read/write reference](../../docs/reference/core/io.md#sicd-and-nitf).

Install the independent tools in a virtual environment using
`tools/sicd/requirements.txt`. Obtain the two metadata fixtures from
[Valkyrie Systems SARkit's pinned source](https://github.com/ValkyrieSystems/sarkit/tree/4a9cbe8637ecd50c4cab81e6b6b960f0f306953f/data).

| File | SHA-256 |
| --- | --- |
| example-sicd-1.3.0.xml | f81e44c54e63a6bc8a2d97c86bccff02888cd3ade3005f1d9c2743d390ee8eb5 |
| example-sicd-1.4.0.xml | 77fbf6c61d7a0436e872e57c1de3bf24f12bf44c80ddc28e71ec6dd87fd776af |

Configure the existing SDK build with these additional options.

```sh
cmake -S . -B build/sicd \
  -DCURF_BUILD_SICD=ON -DCURF_BUILD_CORE_TESTS=ON \
  -DCURF_SICD_INTEROP_PYTHON=/path/to/venv/bin/python \
  -DCURF_SICD_MONO_XML=/path/to/example-sicd-1.3.0.xml \
  -DCURF_SICD_BISTATIC_XML=/path/to/example-sicd-1.4.0.xml
cmake --build build/sicd --target curf_sicd_c curf_sicd_device_test \
  curf_sicd_matx_test curf_sicd_example
ctest --test-dir build/sicd -R '^curf.sicd_interop$' --output-on-failure
```

SARkit generates the reference containers using pinned XSDs. The test also
validates the 1.3.0 monostatic fixture against the 1.4.0 XSD to obtain a 1.4.0
monostatic fixture. C11 code authors each output using strided, reverse-order
windows. The independent reader compares every complex pixel using bounded
windows, validates metadata, and checks the NITF and SICD relationships. SarPy
also reads the 1.3.0 output. The crop example consumes geographic corners
projected by SARkit and the script checks the resulting extent and complex
pixel. CUDA testing exercises stream completion, capture refusal, narrowing
and recovery. The MatX consumer reads through the public tensor adapter.

The fixture generation step materializes the bounded synthetic reference
image. The output comparison reads 64 rows at a time. Fixture inputs and test
outputs stay outside Git.
