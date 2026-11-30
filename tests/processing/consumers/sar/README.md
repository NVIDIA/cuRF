<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SAR workflow regression compositions

These retained C++20 regression consumers use the installed cuRF API without Holoscan, MatX or parent-repository headers. The application owns history, output storage, grid choices and completion. They preserve the six-workflow numerical checks alongside the C11/C++20 CPHD regression consumers. The two public CPHD examples cover [standalone image formation and midpoint autofocus](../../../../examples/core/sar/README.md).

Enable `CURF_BUILD_CORE_TESTS` in the standalone project, or build the copied `tests/processing/consumers` directory against an installed SDK. Each workflow accepts a midpoint backend name. The default is `block_taylor_fast`. For the autofocus regression, this selects the final formation backend. Unsupported selectors return an error.

Pass `explicit_tx_rx` to spotlight, independent images, video, tiled strip or continuous strip to use direct Tx/Rx. The first four also exercise `block_taylor_two_leg_fp64` on fixed grids. Continuous strip uses direct Tx/Rx for scrolling.

```sh
./curf_sar_spotlight
./curf_sar_independent
./curf_sar_video
./curf_sar_tiled
./curf_sar_continuous
./curf_sar_autofocus
./curf_sar_video direct_fp64
./curf_sar_continuous explicit_tx_rx
./curf_sar_tiled block_taylor_two_leg_fp64
```

| Example | Library composition | Application responsibility shown |
| --- | --- | --- |
| [Spotlight](spotlight.cpp) | Range compression, matching sampling and finite formation | Select one complete aperture and observe completion. |
| [Independent images](independent.cpp) | Replace geometry, add, snapshot and reset | Choose each image's grid and collection boundary; compare with fresh formation. |
| [Video SAR](video.cpp) | Add, remove original outgoing data, add incoming data and snapshot | Retain history and choose aperture membership. Pulses 0–7 become 4–11 by removing 0–3 and adding 8–11. |
| [Tiled strip](tiled.cpp) | Form tiles, compute physical offsets and copy into a canvas | Allocate a 5-by-9 canvas and explicitly replace one overlapping column with the second tile. No automatic blending/reprojection. |
| [Continuous strip](continuous.cpp) | Add, scroll whole rows, add and snapshot | Choose scroll cadence and accept that fresh rows contain only post-scroll pulses. Removal stays disabled until reset/replacement. |
| [Autofocus](autofocus.cpp) | Polar points, auxiliary formation, selective PGA, explicit phase transfer/application and final formation | Choose a qualified Fourier grid/centre and per-stage backends; retain clean/corrupted physical fixtures and report affine phase ambiguity. |

The shared [scene](../common/sar_scene.hpp) prepares a known zero-delay point target, nine frequency samples per pulse, seventeen compressed bins, float samples and double geometry at 15 km standoff. Its independent center-pixel expectation is count*9/17 times the complex sample amplitude. Independent/video snapshots are compared with finite formation; continuous-strip checks separately retained overlap and new contributions. These small checks teach composition and catch state mistakes; they are not a performance benchmark, a broad scene qualification or a replacement for the independent numerical test suite.

The managed-memory [payload helpers](../common/cuda.hpp) belong to the application. They keep examples readable and retire storage after its stream completes. Library consumers can use their own allocation/pool policy; cuRF borrows DLPack payloads and exposes no MatX tensor type.

## Physical polar autofocus

The [autofocus fixture](autofocus_scene.hpp) independently synthesizes five physical point targets, a straight 128-pulse aperture, 64 frequency samples, 257 compressed bins and a non-affine phase error. Samples are float and geometry double. It uses an explicit range-bearing auxiliary grid with A*ds*dtheta=lambda/2 and aperture centre floor((A-1)/2). Those choices establish the first-order Fourier/order relationship; equal vector lengths do not. The original application's endpoint-derived geometry remains available separately and is not silently changed.

```mermaid
flowchart LR
    History[Corrupted phase history] --> Compression[Captured range compression]
    Geometry[Explicit polar geometry] --> Points[Generate points]
    Compression --> Auxiliary[Auxiliary backprojection]
    Points --> Auxiliary
    Auxiliary --> PGA[Selective PGA outside capture]
    PGA --> Mapping[Explicit phase to pulse mapping]
    Mapping --> Apply[Subtract estimated phase]
    Compression --> Apply
    Apply --> Formation[Captured final product backprojection]
    ProductGrid[Caller product grid] --> Formation
```

Auxiliary formation uses `direct_fp64` for phase estimation. The command-line backend controls final product formation and defaults to `block_taylor_fast`.

The product grid resolves azimuth at four samples per auxiliary bearing interval. A coarse grid can turn PGA's unobservable subpixel translation into an apparent loss of sampled focus. Reporting removes only the accepted affine phase ambiguity and compares a resolved-grid fourth-power focus metric against separately synthesized clean history. Fixed fixture budgets require phase RMS below 0.05 rad, improvement above the corrupted image and at least 95% of clean-image focus. Both tested product backends recover approximately 99.7%; this is not an absolute geolocation guarantee or a universal scene/default qualification.

The example warms and records two processing subchains around host-driven PGA: point generation/compression/auxiliary formation, then mapping/phase application/product formation. Application-owned Graph retains their CUDA objects; buffers/context survive retirement. Recording must not add an extra numerical update. Eager clean-history diagnostics also run while those graphs are idle. All history, sampling, affine reporting and product-grid choices belong to the example.
