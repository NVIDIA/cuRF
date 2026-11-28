<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Inspect and crop a SICD product

Build against an installed cuRF SDK configured with `CURF_BUILD_SICD=ON`.

```sh
cmake -S examples/sicd -B sicd-example -DCMAKE_PREFIX_PATH=/path/to/curf
cmake --build sicd-example
sicd-example/curf_sicd_example input.nitf
```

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
