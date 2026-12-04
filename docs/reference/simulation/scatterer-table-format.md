<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Scatterer table file format

A scatterer table holds the scattering centers of one rigid target for a grid of monostatic look
directions. `curf-bake-scatterers` writes one from a mesh; any other tool can write one by
following this page. The simulator reads the file, finds the bin for the current look direction
and emits that bin's centers as point carriers. The format does not depend on the producer.

Format version: **1.0**. The suggested file extension is `.curfsct`.

## Byte order and types

Every number is little-endian. `u8`, `u32` and `u64` are unsigned integers of 1, 4 and 8 bytes;
`f32` is an IEEE 754 binary32 float; `c64` is a complex number stored as two `f32`, real part
first.

## Layout

A file is a 128-byte header followed by up to six sections in this order:

| Order | Section | Contents | Bytes |
|---:|---|---|---|
| 1 | metadata | UTF-8 JSON object ([Metadata](#metadata)) | metadata size |
| 2 | bin offsets | `u64[bin count + 1]` | 8 × (bin count + 1) |
| 3 | positions | `f32[center count][3]`: x, y, z of each center | 12 × center count |
| 4 | scattering | `c64[center count][3]`: S_hh, S_hv, S_vv of each center | 24 × center count |
| 5 | alpha | `f32[center count]`; only when metadata `alpha` is `power_law` | 4 × center count |
| 6 | bounce order | `u8[center count]` | center count |

The layout is canonical; readers refuse any other:

- Each section starts at the first multiple of 8 at or after the end of the previous one (the
  metadata section starts at byte 128).
- Padding bytes between sections are zero.
- The file ends exactly where the bounce-order section ends; there is no trailing padding.

Centers are stored bin after bin. The centers of bin *b* are rows `offsets[b]` to
`offsets[b + 1] - 1` of every per-center section. A bin may hold no centers
(`offsets[b] == offsets[b + 1]`).

## Header

| Offset | Size | Type | Field | Value |
|---:|---:|---|---|---|
| 0 | 8 | bytes | magic | `43 55 52 46 53 43 54 00` (`CURFSCT` and a zero byte) |
| 8 | 4 | `u32` | major version | 1 |
| 12 | 4 | `u32` | minor version | 0 |
| 16 | 8 | `u64` | metadata offset | 128 |
| 24 | 8 | `u64` | metadata size | bytes of the JSON text |
| 32 | 8 | `u64` | bin count | number of grid bins |
| 40 | 8 | `u64` | center count | total centers in all bins |
| 48 | 8 | `u64` | bin offsets offset | start of section 2 |
| 56 | 8 | `u64` | positions offset | start of section 3 |
| 64 | 8 | `u64` | scattering offset | start of section 4 |
| 72 | 8 | `u64` | alpha offset | start of section 5, or 0 when there is no alpha section |
| 80 | 8 | `u64` | bounce offset | start of section 6 |
| 88 | 8 | `u64` | file size | total bytes of the file |
| 96 | 32 | bytes | SHA-256 | digest of bytes 128 to the end of the file |

The digest covers the metadata, every section and the padding between them, but not the header.
A writer computes it last and then writes the header.

## Metadata

The metadata section is one JSON object ([RFC 8259](https://www.rfc-editor.org/rfc/rfc8259)),
nested at most 64 levels deep. Readers ignore keys not listed here.

| Key | Type | Required value or meaning |
|---|---|---|
| `format` | string | `"curf.scatterer_table"` |
| `producer.name` | string | Name of the tool that wrote the file; not empty. |
| `producer.version` | string | Free text. |
| `frequency_hz` | number | Centre frequency of the data, Hz; finite and > 0. |
| `max_bandwidth_hz` | number | Widest radar bandwidth the data is valid for, Hz; finite and > 0. |
| `polarization` | string | `"monostatic_symmetric"` |
| `basis` | string | `"phi_theta"` ([Polarization basis](#polarization-basis)) |
| `grid.type` | string | `"azel_rows"` |
| `grid.azimuth_min_deg` | number | Start of the azimuth span, degrees; finite. |
| `grid.azimuth_span_deg` | number | Width of the azimuth span, degrees; in (0, 360]. 360 covers the full circle. |
| `grid.elevation_min_deg` | number | Lowest elevation, degrees; ≥ −90. |
| `grid.elevation_max_deg` | number | Highest elevation, degrees; ≤ 90 and > `elevation_min_deg`. |
| `grid.azimuth_counts` | array of integers | Bins in each row, lowest row first; at least one row, each entry 1 to 2³² − 1. |
| `alpha` | string | `"none"`, or `"power_law"` when the alpha section is present. |
| `provenance` | object | Producer-specific record, such as source file hashes and tool parameters. Any object, `{}` included. |

The bin count in the header must equal the sum of `grid.azimuth_counts`.

## Frames and look direction

Positions are in the target's body frame, in metres: +x toward the nose (or front), +y to port
(left), +z up, as for every body and mesh in cuRF
([simulation conventions](conventions.md#coordinate-frames)). A table baked from an OBJ uses the
OBJ's own coordinates.

The look direction of a bin is the unit vector from the body origin **toward the radar**, in the
body frame. Its azimuth is measured from +x toward +y, and its elevation up from the x-y plane:

```math
\hat d = (\cos e \cos a,\ \cos e \sin a,\ \sin e)
```

A radar ahead of a level target is at azimuth 0, elevation 0. A ground radar seeing an aircraft
overhead is at negative elevation in the aircraft's body frame; an airborne radar looking down at
a vehicle is at positive elevation in the vehicle's frame.

## Grid

The `azel_rows` grid divides the elevation range into equal rows and each row into equal azimuth
bins:

- Row height: *h* = (`elevation_max_deg` − `elevation_min_deg`) / *R*, with *R* the number of
  rows. Row *r* covers elevations from `elevation_min_deg` + *r h* to `elevation_min_deg` +
  (*r* + 1) *h*.
- Bin width in row *r*: *w*ᵣ = `azimuth_span_deg` / `azimuth_counts[r]`. Bin *c* of row *r*
  covers azimuths from `azimuth_min_deg` + *c w*ᵣ to `azimuth_min_deg` + (*c* + 1) *w*ᵣ.
- Bins are numbered row by row from the lowest row, and within a row from `azimuth_min_deg`:
  bin = `azimuth_counts[0]` + … + `azimuth_counts[r − 1]` + *c*.
- The centre of a bin is the middle of its elevation and azimuth ranges.

Any row counts are valid. `curf-bake-scatterers` uses rows about one step high and about
360 cos *e* / step bins per full row, with *e* the row's centre elevation, so bins have roughly
equal solid angle.

The simulator finds the bin of an aspect (*a*, *e*) as follows:

1. The aspect is outside the table when *e* < `elevation_min_deg` − 10⁻⁹ or
   *e* > `elevation_max_deg` + 10⁻⁹ degrees.
2. Row *r* = ⌊(*e* − `elevation_min_deg`) / *h*⌋, clamped to 0 … *R* − 1. A row edge belongs to
   the row above it; the top edge belongs to the last row.
3. Offset *o* = (*a* − `azimuth_min_deg`) mod 360, in [0, 360); an offset within 10⁻⁹ degrees
   below 360 counts as 0. With a span below 360, the aspect is outside the table when
   *o* > `azimuth_span_deg` + 10⁻⁹.
4. Column *c* = ⌊*o* / *w*ᵣ⌋, clamped to 0 … `azimuth_counts[r]` − 1. A bin edge belongs to
   the next bin; the far edge of a partial span belongs to the last bin.

A span of 360 degrees wraps: azimuth −0.001 and 359.999 are in the same bin.

## Centers

| Field | Meaning |
|---|---|
| position | Body-frame position of the center, m. Finite. |
| S_hh, S_hv, S_vv | Monostatic scattering matrix in √m², backscatter-alignment (BSA) convention, in the bin's [polarization basis](#polarization-basis). S_vh = S_hv by reciprocity. Finite. |
| alpha | With `alpha: power_law`: the center's scattering at frequency *f* is S (*f* / `frequency_hz`)^alpha. Finite. |
| bounce order | 1 for a single reflection, 2 or more for a multiple-bounce path, 0 when unknown. |

The radar cross section of one center is σ = |S|² m² for the polarization pair. S excludes the
propagation phase: a point at the center's position with amplitude S, plus the two-way phase to
that point, reproduces the center's return. This is the amplitude convention of
[complex-scene scattering](../../explanation/simulation/physics/complex-scene-scattering.md).

### Polarization basis

S of every center in a bin is expressed in that bin's basis, evaluated at the bin centre
(*a*, *e*):

```math
\hat h = \hat\varphi = (-\sin a,\ \cos a,\ 0), \qquad
\hat v = \hat\theta = (\sin e \cos a,\ \sin e \sin a,\ -\cos e)
```

ĥ, v̂ and the look direction are orthonormal. The simulator rotates S from this basis into the
radar's horizontal and vertical axes at run time. Reversing v̂ changes only the sign of S_hv.

Tables baked by `curf-bake-scatterers` carry S_hv = 0: the complex-scene physical-optics and
ray-tracing solvers model co-polarized scattering only. A producer with cross-polarized data
writes S_hv in the basis above.

## Validation by readers

A reader refuses the file, naming it, when:

- the file is shorter than 128 bytes or the magic is wrong;
- the major version is not 1 (any minor version is read);
- the counts in the header are too large to address, or any section offset, or the file size,
  differs from the canonical layout;
- the file's size on disk differs from the header's file size;
- a padding byte is not zero;
- the SHA-256 does not match;
- the metadata is not valid JSON, misses a required key, has a key of the wrong type, or has a
  `format`, `polarization`, `basis`, `grid.type` or `alpha` value other than those above;
- `alpha` disagrees with whether the alpha section is present;
- the grid's bin count differs from the header's, a row has no bins, or a value is out of range;
- the bin offsets do not start at 0, decrease, or do not end at the center count;
- a position, S or alpha value is not finite.

## Versions

A change that older readers could misread raises the major version; they then refuse the file.
A change that older readers can ignore, such as a new metadata key, raises the minor version.
