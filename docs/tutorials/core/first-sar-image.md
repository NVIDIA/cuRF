<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Form a SAR image with CPHD and MatX

Use an installed Core SDK to focus a small synthetic CPHD collection. You'll
read frequency-domain phase history, compress it in range, and form an image on the GPU.

## Install the Core SDK

Start in the cuRF source checkout in the [development container](../../how-to/install/use-the-container.md)
or on a machine with the [build dependencies](../../how-to/install/build-and-install.md#requirements).
The example requires CMake 3.30.4 or newer and the installed MatX adapter. You also
need Python 3 to generate the input, tinyxml2 11.0.0 for CPHD, and an NVIDIA GPU
supported by the SDK. The commands use CUDA architecture 90 for Hopper. Set
`gpu_arch` to your GPU's architecture before building.

```bash
gpu_arch=90
prefix="$PWD/build/processing-install"
deps_prefix=/opt/curf/deps
revision=$(git rev-parse HEAD 2>/dev/null || printf unknown)
cmake -S . -B build/processing-sdk -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$prefix" -DCURF_CUDA_ARCHITECTURES="$gpu_arch" \
  -DCMAKE_PREFIX_PATH="$deps_prefix" -DCURF_BUILD_REVISION="$revision" \
  -DCURF_BUILD_SIMULATOR=OFF -DCURF_BUILD_TESTS=OFF -DCURF_BUILD_CPHD=ON
cmake --build build/processing-sdk
cmake --install build/processing-sdk
```

Outside the container, set `deps_prefix` to your dependency prefix. If tinyxml2
is shared, follow the [library path instructions](../../how-to/install/build-and-install.md#add-tinyxml2-for-cphd-or-sicd).

## Generate the input and build the example

The SDK installs a small sample generator alongside the image-formation example. It writes a CPHD file with 128 synthetic pulses and 64 frequency samples per pulse.
Use the `clean` mode to generate phase history for five point targets.

```bash
mkdir -p build/first-image-data
example="$prefix/share/curf/examples/core/sar"
PYTHONPATH="$example/sample" python3 -c \
  'import sys; from image_formation_fixture import write; write(sys.argv[1], "clean")' \
  "$PWD/build/first-image-data/targets.cphd"

cmake -S "$example" \
  -B build/first-image -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$prefix;$deps_prefix" -DCMAKE_CUDA_ARCHITECTURES="$gpu_arch"
cmake --build build/first-image --target curf_image_formation
```

The example uses MatX for its GPU storage and links `cuRF::core`. It also links `cuRF::cphd` for file input and
`cuRF::matx` for tensor arguments.

## Focus the collection

```bash
build/first-image/curf_image_formation \
  --input build/first-image-data/targets.cphd \
  --output build/first-image-data/focused --pulses 128 --size 128 --spacing 16
```

The application reads the phase history and aperture metadata, creates a grid centered
on the scene reference point, and backprojects the range-compressed data onto that grid.

| Output | What to look for |
| --- | --- |
| `focused.pgm` | Grayscale log-magnitude preview with bright returns from the targets |
| `focused.npy` | A 128 × 128 complex image with finite values and nonzero return power |
| `focused.json` | The selected aperture, image grid, propagation model, and backend diagnostics |

Open the PGM in an image viewer. The NPY preserves the complex phase for further processing.
The JSON records the choices that went into the result.

Continue with [imaging another CPHD collection](../../how-to/core/cphd-image.md)
or [passing your own GPU data](../../how-to/core/pass-your-own-data.md).
