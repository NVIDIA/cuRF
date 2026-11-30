<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# CPHD image formation and autofocus

The two C++20 examples process one aperture from a CPHD collection using MatX for GPU storage and cuRF for radar processing. Use `curf_image_formation` to learn how to configure propagation and form an image. Use `curf_image_autofocus` to learn how to estimate and apply phase-gradient autofocus (PGA).

```mermaid
flowchart LR
    CPHD[Local CPHD file] --> Read[Bounded native read]
    Read --> Compression[Range compression]
    Compression --> Standalone[Standalone product backprojection]
    Compression --> Auxiliary[Autofocus auxiliary backprojection]
    Auxiliary --> PGA[Estimate PGA phase and transfer to pulses]
    PGA --> Apply[Apply pulse phase to compressed profiles]
    Compression --> Apply
    Apply --> Corrected[Autofocus product backprojection]
    Standalone --> Files[Complex image, preview and diagnostics]
    Corrected --> Files
```

## Try the small synthetic collection

The [first SAR image tutorial](../../../docs/tutorials/core/first-sar-image.md)
builds from the installed example and uses its bundled Python generator to make
128 pulses of point-target data. Start there for a small download-free run.
The recorded collection below also supports the full image-formation and autofocus workflow.

## Download the example data

Use the Kourou collection from [Umbra's Open Data Program](https://umbra.space/open-data/), distributed under CC BY 4.0 through the [AWS Open Data registry](https://registry.opendata.aws/umbra-open-data/). The following download is approximately **4.19 GiB (4,493,762,824 bytes)**. No AWS account is required. Keep the file outside the SDK/source installation; the program reads only the selected pulse subset. The application does not download data automatically.

Run in Bash with curl installed:

```bash
mkdir -p data
base='https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com'
key='sar-data/tasks/Kourou,%20French%20Guiana/1378d9a4-8eb3-4d5c-96ce-15797a5a8d27/'
key+='2023-06-24-13-22-56_UMBRA-05/2023-06-24-13-22-56_UMBRA-05_CPHD.cphd'
curl --fail --location --continue-at - "$base/$key" -o data/kourou.cphd
```

The exact object URL was checked on 2026-11-16. A local copy of 2023-06-24-13-22-56_UMBRA-05_CPHD.cphd can be used directly without downloading again. Preserve Umbra attribution when redistributing outputs; see the linked dataset licence.

## C++ implementation

The C++ sources and their build target live in cpp/. This workflow-level guide keeps data, processing assumptions and expected outputs together; future language implementations can live alongside cpp/.

## Build

Use the unified SDK with MatX 1.1.0 / CCCL 3.3.4 and 64-bit indices, GCC 13, CUDA 13
and tinyxml2 11.0.0. Supply matching packages explicitly; the example does not fetch or
resolve a second SDK.

```sh
cmake -S . -B build/image-formation \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH='<matching dependencies>' \
  -DCURF_CUDA_ARCHITECTURES='<explicit architectures>' \
  -DCURF_BUILD_CPHD=ON -DCURF_BUILD_IMAGE_FORMATION=ON
cmake --build build/image-formation --parallel 2 --target curf_image_formation curf_image_autofocus
```

Build from an installed SDK without this checkout (the SDK must itself have been configured with
`-DCURF_BUILD_CPHD=ON`; otherwise CMake stops with `Required cuRF component unavailable: cphd`):

```sh
cmake -S '<SDK>/share/curf/examples/core/sar' -B image-build \
  -DCMAKE_PREFIX_PATH='<SDK>;<matching dependencies>' \
  -DCMAKE_CUDA_ARCHITECTURES='<explicit architectures>'
cmake --build image-build --parallel 2
```

The application links [`cuRF::core`](../../../docs/how-to/install/use-from-cmake.md), `cuRF::cphd` and optional tensor integration
`cuRF::matx`. Ordinary C11/DLPack and C++ consumers remain MatX-independent. Existing
simulator examples coexist with this application.

## Form one image

```bash
./build/image-formation/examples/core/sar/curf_image_formation \
  --input data/kourou.cphd --output output/kourou
```

Defaults select channel 0, the central 512 pulses and a 256-by-256 image with 1 m spacing, centred on the SRP at selected pulse floor((P-1)/2). The product follows a curved WGS84 surface at that SRP's ellipsoidal height, with columns along projected aperture displacement. Use --height METRES to override the constant ellipsoidal height.

For Kourou the defaults start at vector 11431. The range compressor uses a rectangular window, backward normalization and the native AmpSF scaling from the reader. This example uses the next power of two at least as large as the sample count, plus one, for its FFT length.

| Propagation | Backend | Use when |
| --- | --- | --- |
| `effective_center` (default) | `block_taylor_fast` (default), or `direct_fp64` for lower arithmetic error | The product setup certifies the midpoint and common-axis approximation. |
| `explicit_tx_rx` | `direct_fp64` (default for this model) | The two legs need separate evaluation and the common-axis phase bound fits the product budget. |

```bash
image-build/curf_image_formation --input data/kourou.cphd --output output/kourou-two-leg \
  --propagation explicit_tx_rx
```

Both propagation models use the first selected pulse’s SC0 and SCSS as the common frequency axis. The setup checks the full product surface and permits bounded drift. The documented 512-pulse Kourou selection has a direct Tx/Rx common-axis bound of about 0.0000915 rad. Midpoint also spends part of the phase budget on collapsing the two paths.

The standalone example calls `derive_sar_product_setup`, materializes the curved XYZ surface, rebases the trajectory and points to one ENU frame, and calls configured backprojection after range compression. Experimental builds also accept the two [NVRadar midpoint IDs](../../../docs/reference/core/backprojection.md#experimental-nvradar-backends).

## Write a slant-plane SICD

The options below are demonstration controls. The independently documented
SDK functions are the supported integration interface.

Enable `CURF_BUILD_SICD=ON` when building the SDK. The same standalone executable
accepts `--output-format sicd` and writes `PREFIX.nitf` with complex pixels and SICD 1.3.0
metadata. The command below uses 512 centre pulses from the Kourou collection.

```bash
mkdir -p output
image-build/curf_image_formation --input data/kourou.cphd --output output/kourou-slant \
  --output-format sicd --pulses 512 --size 128 --row-spacing 0.2 --column-spacing 10
```

- The selected aperture determines range and cross-range bandwidth. Set each spacing so
  its Nyquist interval contains the corresponding support. `--spacing` supplies the
  common value when either axis is unspecified. Use `--rows` and `--columns` for a
  rectangular image. Each defaults to `--size`.
- This authoring profile accepts CPHD 1.1.0 monostatic FX spotlight with `SGN=-1`,
  a fixed SRP, one selected channel and unclassified metadata. The collection must
  supply reference geometry, per-pulse timing, position, velocity, and valid FX bounds.
  The example masks samples outside `FX1`/`FX2` and preserves the reader's `AmpSF` scaling.
- The grid is a slant plane through the SRP, with the reference at zero-based pixel
  `(rows/2, columns/2)` using integer division. The plane is oriented at the midpoint
  of the selected reference times. Rows increase with slant range. The image uses
  `Grid/Type=PLANE`, `ImagePlane=SLANT` and `ImageFormAlgo=OTHER`.
- The same grid sets the backprojection samples and SICD metadata. The reference
  trajectory is fitted to Tx/Rx midpoints and checked against the native positions and
  velocities. The app reports its fit residual and sampled range/range-rate projection
  discrepancy. The output removes the spatial carrier at the SCP and declares the nominal
  support and impulse-response widths from the processed samples.
- `--height` sets the ellipsoidal height for the projected geographic corners in SICD
  mode. It defaults to the SRP height and leaves the focus plane through the SRP. Use
  curved-grid NPY when you want to focus on the WGS84 surface itself.
- The default midpoint backend is `block_taylor_fast`. The setup may ask for
  `--propagation explicit_tx_rx` when the midpoint approximation exceeds the bound.
  The two-leg path then uses `direct_fp64`. This workflow applies neither autofocus
  nor radiometric calibration. It publishes the NITF atomically and refuses an existing
  destination unless `--overwrite` is set.

Processing times use the selected pulses' range-weighted reference times. The
collection duration includes the receive extent of the whole collection. The
published ARP polynomial uses collection start as its time origin, and the setup
chooses the lowest order that meets the fit and projection tolerances.

In C++, `read_spotlight` reads CPHD collection facts and the selected PVP fields in one
bounded pass. `SlantPlaneSetup` combines those pulse timings and valid FX bounds
with native trajectory and sampling tensors.
It returns the ECEF and local grids, trajectory diagnostics, nominal spectrum and
half-open FX intervals. Pass its product geometry to `make_slant_plane_metadata` to carry the
actual processed extent into SICD. Call `mask_sar_fx` before range compression and
`center_sar_spatial_carrier` after backprojection, using the resolved carrier. Both
operations accept DLPack device tensors on the caller's stream. The example allocates
the tensors, selects the backend, and writes the result.

## Apply phase-gradient autofocus

Move previous `curf_image_formation` commands that use `--iterations`, `--auxiliary-rows` or `--scatterers` to `curf_image_autofocus`. It keeps the midpoint product and adds a polar auxiliary image with 128 range rows by default. One `--backend` sets both backprojections. The default is `block_taylor_fast`. Choose `direct_fp64` for Double. Use backend IDs in both examples.

```bash
image-build/curf_image_autofocus --input data/kourou.cphd --output output/kourou-autofocus
image-build/curf_image_autofocus --input data/kourou.cphd --output output/kourou-reference \
  --backend direct_fp64
```

The original collection is already well focused. PGA may accept no correction and report termination=2 (sharpness refusal); in that case the zero phase correction preserves the original data. The program still writes the image and reports that outcome. It does not inject artificial errors into downloaded data, promise an improvement, or silently substitute a different focusing method.

## Output

The output prefix produces three files, overwriting previous files at those paths:

| File | Meaning |
| --- | --- |
| kourou.npy | Final complex64 image, little endian, C order; shape is rows by columns. |
| kourou.pgm | Portable grayscale preview of the same image: log magnitude over 60 dB, peak at white, row zero at the top. |
| kourou.json | Curved-surface definition and height source, selected aperture, propagation model, backend ID and approximation diagnostics. The autofocus example also writes the PGA outcome, phase mapping and estimated pulse phases. |

Open the PGM with an image viewer. NPY is a standard numerical-array file, readable with NumPy if further analysis is needed; Python is not needed to run image formation. The preview carries no georeferencing. The complex array and explicit Cartesian geometry are not a SICD/NITF product, terrain correction or an absolute geolocation guarantee. See the [I/O guide](../../../docs/reference/core/io.md) for the optional SICD component and its supported product profile. Files are written sequentially; a write failure can leave a partial output set.

## Scientific and resource boundaries

- The reader accepts uncompressed CPHD 1.1.0 CF8/CI4/CI2 in FX or TOA. This image-formation example requires FX, SGN=-1 and valid SIGNAL pulses. It performs no domain or sign conversion; the documented dataset remains the qualified real-data example.
- The product is a constant-height WGS84 surface. Nominal pixel spacings describe a centred tangent chart projected along the centre normal; they are not constant geodesic distances. The initial library profile permits a chart radius up to 100 km and absolute ellipsoidal height up to 100 km. This is a reference-height surface, not measured terrain. No DEM or vertical-datum conversion is performed.
- The common-axis phase bound covers the full product for standalone formation and the product and auxiliary domains for autofocus. Effective-centre formation also includes the reference-subtracted midpoint bound. The combined bound must be at most 0.02 rad by default; sampled corners are not an admission proof. The installed affine-grid examples also qualify [explicit Tx/Rx](../../../docs/reference/core/cphd.md#image-formation-subset).
- PGA uses a small-angle, nearly uniform projected aperture model. Bearing spacing obeys P*ds*dtheta=lambda/2, with phase-coordinate origin -floor((P-1)/2)*ds. Library defaults permit at most 0.05 projected pulse samples of transverse trajectory deviation, 0.01 aperture/range ratio and 0.01 rad auxiliary half-angle. These independently exercised model guards do not bound total autofocus error. Defaults can be overridden through SarImageRequest; the example uses them unchanged.
- The 0.02 rad phase-only allocation bounds an ideal positive-weight coherent point-target sum's power loss by about 0.00174 dB. It does not bound backend arithmetic, interpolation, waveform/motion compensation, terrain or geolocation error. Large conservative bounds can refuse an otherwise usable aperture. No pulses are silently removed or resampled, and no backend is changed automatically.
- Selection, storage, file export and completion remain application responsibilities. cuRF constructs the requested surface, autofocus sampling and phase mapping; compression, auxiliary formation, PGA, phase application and final formation remain separate visible calls. Execution is eager; capture regression fixtures qualify GPU paths separately. Host setup and PGA remain outside capture.
- History and profile storage are capped at 1 GiB combined. Standalone formation uses one profile buffer, and autofocus uses two. Image, point and backend scratch storage have separate bounds. Sizes/selection are checked before payload allocation. PGA runs outside graph capture and reports refusal/stopping diagnostics.

## Code and qualification

Read `cpp/main.cpp` for product-only setup, curved sample points, range compression and configured backprojection. Read `cpp/autofocus.cpp` for combined midpoint setup, polar auxiliary formation, PGA, phase transfer and the corrected product. The shared `product.hpp` binds native aperture inputs and performs signal reading and range compression.

Independent test tooling packs clean/corrupted point-target CPHD files without calling cuRF's simulator, phase application or writer. It checks affine-removed phase error, clean-focus recovery, NPY/PGM payloads, both product backends and explicit refusal of unsupported metadata/trajectory cases. Both applications are built from installed sources against a relocated SDK. Synthetic structural fixtures do not establish full CPHD schema interoperability or accuracy for arbitrary real scenes.

The [Core SDK qualification](../../../docs/explanation/core/validation.md) identifies the synthetic fixtures and real products covered by each check.
Independent fixtures retain their phase/focus budgets; finite images alone do not establish
real-scene accuracy. Downloaded products and generated outputs stay outside Git.

## Reading the example

Start with `cpp/main.cpp` for formation or `cpp/autofocus.cpp` for PGA. Both show the public calls, tensor shapes, caller-owned storage and completion point. The supporting files serve different roles:

| Object or helper | Purpose and boundary |
| --- | --- |
| ApertureMetadata in cpp/collection.hpp | Host MatX tensors and selection values for the selected pulses. read_aperture_metadata selects the aperture, supplies native output storage to cuRF's read_sar_metadata, and applies this example's validation rules. It owns neither the CPHD file nor the signal samples. |
| Public setup | `main.cpp` calls `derive_sar_product_setup`. `autofocus.cpp` calls `derive_sar_image_setup` to obtain both product and auxiliary geometry. |
| MatX tensors | Explicitly shaped managed GPU payloads and CPU tensors for native metadata. |
| Optional cuRF MatX integration | Shared input/output arguments export named MatX tensors and release producer metadata after submission; caller payloads remain alive through completion. |
| Stream and Completion in cuda.hpp | Keep one explicit stream and finish queued work before tensors are released, including when a processing call throws. |
| Config and output helpers | Command-line selection and NPY/PGM/JSON export policy. These belong to the application. |

The CPHD file resource is already represented by curf::io::cphd::File. Adding another collection owner would obscure that lifetime. ApertureMetadata instead groups the per-pulse arrays that must stay aligned: native Tx/Rx/SRP coordinates, midpoint coordinates and frequency axes.

MatX is optional for cuRF callers and deliberately used by this example. GPU arrays are passed directly to the existing functions through shared tensor arguments and the optional curf/interop/matx.hpp registration. The arguments use MatX's versioned DLPack export without copying payloads or synchronizing. The application links cuRF::matx and cuRF::cphd. Named materialized tensors/views are supported; evaluate expressions first. Ordinary cuRF callers can continue using DLPack without MatX. See [the integration contract](../../../docs/reference/core/sar.md).

ApertureMetadata uses MatX tensors allocated with MATX_HOST_MALLOC_MEMORY for native metadata and effective-position output. CPHD reading and SAR setup accept these host tensors directly; no manual descriptors or temporary metadata vectors are needed. The executables copy the selected trajectories and references into managed tensors and queue the ENU transforms in one stream. TensorDescriptor remains available for other applications using ordinary buffers without a DLPack exporter. Internal cuRF shape, dtype, layout, aliasing and device checks apply to every producer.

Completion is declared after all tensor owners and before the first asynchronous submission. Its explicit wait precedes host output access; exception unwinding also drains the stream before ownership is released. Persistent completion failure during cleanup terminates rather than freeing unresolved GPU payloads. No tensor destructor or DLPack export is presented as a synchronization mechanism. Host setup remains synchronous and its result records own no stream, buffer or file.

The example uses curf::constants::speed_of_light_m_per_s from curf/constants.hpp: the exact SI value, 299792458 m/s, exactly representable in double. C callers use CURF_SPEED_OF_LIGHT_M_PER_S from curf/constants.h. Using long double would not improve this constant's value. Mathematical constants use the standard C++ numbers facility. Promoting existing backend arithmetic is a separate scientific change.

### Canonical CPHD I/O walkthrough

Use read_aperture_metadata in cpp/collection.hpp as the entry point for the recommended CPHD I/O pattern. It is application code: it shows how to use the library and which choices a caller must make. Read it alongside cpp/main.cpp, which subsequently reads signal samples into a MatX tensor using the same selection.

| Responsibility | Owner |
| --- | --- |
| Implement file operations, inspect channels/schema, interpret standard fields and native formats, convert byte order, and stage bounded record batches | cuRF File and read_sar_metadata |
| Choose the file path and File lifetime, channel, pulse range and requested optional fields | Application |
| Allocate host MatX tensors, choose their layout and retain them during the synchronous read | Application; shared tensor arguments supply checked producer metadata |
| Validate output views and read every requested field from one matching channel/first/count range | cuRF read_sar_metadata |
| Construct the requested reference-height surface, effective aperture, autofocus sampling and approximation report | cuRF numerical setup, separately from native I/O |
| Choose selection, dimensions/spacing and any model-limit overrides; execute the visible processing stages | Application |

The function's five numbered stages are deliberately explicit:

1. **Select an aperture.** Inspect the channel and choose consecutive pulses, centred by default. Requiring SGN=-1 is this example's processing convention; the native reader preserves the declared sign.
2. **Plan sizes.** Choose the existing odd FFT length and enforce the example's sample, selected-PVP and history/profile budgets. These are application limits rather than general CPHD validity rules.
3. **Supply storage.** Allocate ordinary CPU MatX tensors for native float64 positions and frequency axes. Midpoint also supplies an effective-position output. Allocate an int64 SIGNAL tensor only when that field exists. No value is synthesized for an absent field.
4. **Read native metadata.** Call read_sar_metadata once with a SarMetadataOutputs view and explicit channel/first/count. cuRF handles standard field lookup, component order, formats, byte order, output validation and shared bounded staging. The example contains no raw record reads or PVP decoder.
5. **Apply the selected-pulse policy.** Reject non-normal SIGNAL values when that field exists. Rejecting one pulse fails the operation; no pulse is dropped or reindexed. The standalone executable validates the product and its common sampling. The autofocus executable also derives the auxiliary geometry and phase mapping. Both refuse unsupported approximations. Without SIGNAL, the example performs no per-pulse flag assessment.

ApertureMetadata owns the returned host MatX tensors; it owns neither the file nor the signal samples. SarMetadataOutputs binds those tensors through the shared writable argument type. Producer exports are obtained only after compatibility checking and released with the local bindings after the synchronous read; returned tensor owners retain the payloads. The optional SIGNAL tensor is local to the read helper and is never allocated or exported when absent. The caller controls the File object's lifetime; cuRF manages its file descriptor and private read staging. The existing memory ownership model is unchanged.

Array row i corresponds to the selected channel's vector first+i. In particular, use the returned aperture.first for the later signal read, because config.first=-1 is an application sentinel for central selection. Passing identical channel/first/count values preserves metadata/sample association; separate reads do not automatically join mismatched selections.

A cuRF read failure propagates to main's error handler. Its outputs are invalid after failure, and this function releases its local arrays rather than returning a partial aperture. Successful native extraction establishes format/layout correctness; the explicit application policy and library numerical setup establish the bounded processing profile.

The retained **64 MiB selected-PVP cap** limits this demonstration's selected metadata span; the library reads in bounded batches rather than loading that span at once. It is distinct from the reader's **1 MiB staging target** and **64 MiB single-record cap**. The **1 GiB history/profile cap** covers the complex64 history and one range-profile array for standalone formation or two for autofocus. Metadata, images, points and backend scratch use additional storage.

### MatX integration qualification

Installed/relocated consumer checks cover the shared tensor adapter and explicit MatX
component separately. See the [Core SDK qualification](../../../docs/explanation/core/validation.md) for the tested configurations.

## Coordinate frames

The setup call interprets native aperture metadata and constructs the curved constant-height WGS84
surface in ECEF. The example then creates one `EcefEnuTransform` at the product centre and applies
it to antenna positions, SRP references and both generated point arrays before backprojection.
This translates and rotates the same physical points; the surface retains Earth curvature.
Geometry remains double, and numerical transform status is checked before forming either image.

JSON `frame`, surface centre and row/column directions still describe ECEF output geolocation.
`processing_frame` is `ENU`; `processing_origin_ecef_m` and `processing_anchor` record its origin
and latitude/longitude degrees plus ellipsoidal height metres. No DEM, datum conversion, time
conversion or automatic backend substitution is involved. Float ECEF data cannot regain precision
through conversion; subtract the double origin before narrowing any local geometry.

## Profiling processing stages

The example labels metadata, geometry setup, signal I/O, compression, auxiliary formation, PGA,
phase transfer, final formation and export with standard NVTX profiler ranges. They add no waits
or sample copies and do not turn this eager example into a captured workflow.

```bash
mkdir -p build/benchmark-results
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
  --cuda-trace-all-apis=true --force-overwrite=true \
  -o build/benchmark-results/image-formation \
  build/image-formation/examples/core/sar/curf_image_autofocus --input data/kourou.cphd --output output/profiled
nsys stats --report nvtx_sum,nvtx_gpu_proj_sum,cuda_api_sum \
  build/benchmark-results/image-formation.nsys-rep
```

Host ranges measure submission/setup time, not necessarily GPU completion. Projected GPU spans can
include gaps, JIT/loading and synchronization; use the timeline's kernel durations when attributing
compute cost. First-run initialization and profiled execution are not steady-state throughput.
Keep profiler reports and generated products outside Git.
