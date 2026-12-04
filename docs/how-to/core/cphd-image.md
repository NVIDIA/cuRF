<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Focus a CPHD collection and apply autofocus

Build the [installed image-formation example](../../../examples/core/sar/README.md)
with `cuRF::core`, `cuRF::cphd`, and the MatX adapter. Check that the collection
matches its supported CPHD profile and that the selected channel, aperture, and image
grid fit your workload.

To check the input extent in your own C++20 program, link `cuRF::cphd` and
open the file before selecting the aperture. Opening reads the metadata, so
this check does not copy signal samples.

```cpp
#include <curf/io/cphd.hpp>
#include <filesystem>
#include <iostream>

void report_channel_zero(const std::filesystem::path& path) {
  const curf::io::cphd::File file(path);
  const auto& channel = file.channel(0);
  std::cout << channel.vectors << " vectors, " << channel.samples << " samples each\n";
}
```

From the example's build directory, run the two applications with the same
input and aperture selection. Replace the collection path for your dataset.
The defaults select the central 512 pulses; the 128-pulse collection of the
[first SAR image tutorial](../../tutorials/core/first-sar-image.md) needs
`--pulses 128 --size 128 --spacing 16` on both commands.

```bash
collection=/path/to/collection.cphd
mkdir -p output
./curf_image_formation --input "$collection" --output output/reference
./curf_image_autofocus --input "$collection" --output output/autofocus
```

1. Run `curf_image_formation --input collection.cphd --output output/reference`
   with the desired pulse and grid options. Read the geometry and propagation
   diagnostics in the output JSON. If midpoint accuracy is refused, follow the
   diagnostic and review the [propagation setup](../../reference/core/sar.md).
2. Run `curf_image_autofocus --input collection.cphd --output output/autofocus`
   with the corresponding aperture and grid options. This application uses a midpoint
   product and estimates pulse-phase correction from an auxiliary polar image.
3. Compare the two complex images and inspect the autofocus outcome and applied phase
   in the JSON. A sharpness check can decline a correction. The application still
   emits an image and reports that result.

See the [CPHD reference](../../reference/core/cphd.md) for the supported
file profiles and the [SAR reference](../../reference/core/sar.md) for
the processing stages and their limits.
