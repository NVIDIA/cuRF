<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Native I/O and SICD read/write

For the optional SICD component, the public reader, device access, and writer
headers are `curf/io/sicd.{h,hpp}`, `curf/io/sicd_device.{h,hpp}`, and
`curf/io/sicd_writer.{h,hpp}`.

The SDK provides bounded CPHD and SICD/NITF profiles. Native raw and product-directory writers and simulation serializers have separate contracts.

## SICD and NITF

Enable `CURF_BUILD_SICD` and link the optional `cuRF::sicd` component.
The supported profiles are SICD 1.3.0 monostatic and SICD 1.4.0 monostatic or
bistatic, with uncompressed, single-segment NITF 2.1 and complex-float32 pixels.
The reader and writer use a single complex image segment and a single
`XML_DATA_CONTENT` data extension segment. Pixels use `RE32F_IM32F`, stored
as big-endian IEEE float32 real and imaginary components in pixel order.
The codec supports the RGAZIM, RGZERO, XRGYCR, XCTYAT, and PLANE grids.
Bistatic products require the 1.4.0 namespace and its transmit and receive
metadata. Alternate pixel encodings, additional segments, padded or multiple
image blocks, and unsupported tagged record extensions are rejected.

The [metadata API](../../../include/curf/io/sicd_metadata.h) represents XML as an
ordered, namespace-aware tree and exposes supported NITF identity and security
fields. The codec regenerates container lengths, block layout, and storage-derived
fields. XML input is limited to 16 MiB. See the
[interoperability results](../../explanation/core/validation.md#sicdnitf-qualification) for the
independently checked cases.

Open a read handle to inspect metadata and then fetch rectangular windows into
caller-owned host or device tensors. Row and column are zero-based within
the stored image. The tensor determines the window shape. The complete
product metadata includes its offset in the original full image. Typed grid
inspection exposes the scene center and image axes. The affine ECEF helpers
apply to the SICD PLANE grid.

The writer accepts imported metadata or complete structured metadata supplied
by the caller. Crop helpers preserve the full-image reference and require
geographic corners in SICD order. Provide the acquisition and processing
metadata independently of the pixels. Write disjoint tiles in any order.
Row-major tiles usually coalesce coverage more quickly. A fragmented write
that exceeds the 8 MiB coverage budget leaves the writer usable so a caller can
fill gaps and retry. Call finalize to publish the completed product. Explicit
replacement is available and close discards unpublished data.

Device reads return after queuing the last transfer on the supplied stream.
Keep the destination allocation alive until that stream completes.
Close drains retained transfers. Device writes finish the necessary transfer
and file writes before returning. Both paths reject CUDA Graph capture.
The [standalone example](../../../examples/core/sicd) demonstrates inspection and
crop authoring with staged reads and writes.

### Form a SICD from CPHD

The [standalone CPHD example](../../../examples/core/sar/README.md#write-a-slant-plane-sicd)
can form and write a monostatic FX spotlight SICD 1.3.0 directly. It shares one affine
slant-plane model between backprojection, spectral centring, geolocation and metadata.
The default output is the curved WGS84 NPY image. Callers with their own formation pipeline
can use `curf/io/sicd_slant_plane.hpp` to author metadata from their resolved geometry
and spectrum, then write their complex pixels with the SICD writer.

The checked C SDK exports `curf_cphd_read_spotlight`,
`curf_sar_slant_plane_resolve` and `curf_sicd_metadata_create_slant_plane`.
The CPHD call reads selected PVPs into caller tensors. The setup owns its
resolved geometry and pulse support. SICD authoring takes the geometry together
with collection facts and NITF provenance, with processed extents supplied by
the geometry. Slant-plane setup accepts compact or strided host tensors for the
pulse timing, velocities and frequency bounds. Authoring derives NITF IDATIM
from the source collection time in UTC and defaults an empty FDT to current UTC.
The application supplies the NITF station and security marking and is responsible
for aligning the marking with the source collection classification. The example
checks for unclassified input before submitting GPU work.

## CPHD interface and supported profile

Use the [CPHD format profile](cphd.md) for supported encodings, bounded
read/write operations, metadata ownership, scaling, and finalization.

## Aperture metadata versus imaging

Reusable CPHD extraction owns common native field lookup, units and sample/frequency/trajectory decoding. Callers supply output storage and select a bounded channel/vector range. It does not select scene/grid/model, allocate an application collection, infer sign conversion or certify autofocus suitability.

The public image-formation example uses the documented FX, SGN=-1 and valid SIGNAL subset. TOA I/O support is not TOA image formation; SGN=+1 availability is not implicit negative-phase conversion. Model approximation/setup, CPHD fidelity and image physics are separate acceptance dimensions: format interoperability and the interpretation for a selected workflow are qualified separately.

## Format limits

The SDK does not include an HDF5 backend, GPUDirect Storage, or GPU decompression.
For packed samples, see the [independent I/Q decoder](detection.md#packed-iq).

[Processing qualification](../../explanation/core/validation.md) and the [CPHD tooling guide](../../../tools/cphd/README.md) record evidence and exact limitations. Independent interoperability tools are test tooling, not Python runtime dependencies for C/C++ users.

## SICD entry points

| Task | Checked C / C++ headers | Contract |
| --- | --- | --- |
| Open, inspect metadata, read a host window | [sicd.h](../../../include/curf/io/sicd.h) and [sicd.hpp](../../../include/curf/io/sicd.hpp) | Open once, use stored-image coordinates, and release the read handle after its operations complete. |
| Prepare imported or structured metadata | [sicd_metadata.h](../../../include/curf/io/sicd_metadata.h) and [sicd_metadata.hpp](../../../include/curf/io/sicd_metadata.hpp) | Keep crop-derived and caller-authored metadata consistent with the destination image extent. |
| Create, write and finalize on the host | [sicd_writer.h](../../../include/curf/io/sicd_writer.h) and [sicd_writer.hpp](../../../include/curf/io/sicd_writer.hpp) | Finalize publishes complete coverage. Check finalization before treating the file as an output. |
| Author slant-plane metadata | [sicd_slant_plane.h](../../../include/curf/io/sicd_slant_plane.h) and [sicd_slant_plane.hpp](../../../include/curf/io/sicd_slant_plane.hpp) | Combine resolved spotlight geometry, processed sample extents, and acquisition metadata before writing the product. |
| Transfer windows via CUDA | [sicd_device.h](../../../include/curf/io/sicd_device.h) and [sicd_device.hpp](../../../include/curf/io/sicd_device.hpp) | Respect stream lifetime and keep I/O outside graph capture. |
