<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Inspect and crop a SICD product

Build against an installed cuRF SDK configured with `CURF_BUILD_SICD=ON`.
Use `<SDK>/share/curf/examples/core/sicd` as the CMake source directory when building from the installed example.

```sh
cmake -S examples/core/sicd -B sicd-example -DCMAKE_PREFIX_PATH=/path/to/curf
cmake --build sicd-example
sicd-example/curf_sicd_example input.nitf
```

## Try a generated product

The installed SDK includes the Python 3 fixture generator under the example's
`sample/` directory. Set `SDK` to the install prefix and run:

```sh
python3 "$SDK/share/curf/examples/core/sicd/sample/sicd_fixture.py" build/sicd-data
sicd-example/curf_sicd_example build/sicd-data/native.nitf
sicd-example/curf_sicd_example build/sicd-data/native.nitf build/sicd-data/crop.nitf \
  10 10 20 20 0 0 0 1 1 1 1 0
sicd-example/curf_sicd_example build/sicd-data/crop.nitf
```

Expect a 64 × 128 stored image before cropping, then a 20 × 20 stored image
at offset (10, 10). Use a fresh crop filename on subsequent runs.

The program prints the profile, dimensions, and stored image's offset within the
original full image. Supply a destination, stored-image window, and four corner
latitude/longitude pairs in decimal degrees to produce a new product.

```text
curf_sicd_example INPUT OUTPUT ROW COL ROWS COLS FRFC_LAT FRFC_LON FRLC_LAT FRLC_LON LRLC_LAT LRLC_LON LRFC_LAT LRFC_LON
```

Use geographic corners computed for the selected window, in first-row first-column,
first-row last-column, last-row last-column, and last-row first-column order.
The library preserves the scene center and full-image grid and updates the stored
extent. Some valid-data polygons cannot be cropped by the bounded profile. A window
read can still extract pixels from those regions without authoring a new product.

The example copies logical windows through a bounded host buffer. It publishes the
destination only after the writer verifies complete coverage. The default
exclusive mode reports an error if the destination already exists.
