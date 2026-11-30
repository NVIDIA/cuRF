<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Array geometry and steering

The public headers are `curf/signal/steering.{h,hpp}`,
`curf/coordinates/array_geometry.{h,hpp}`, and `curf/coordinates/angles_device.{h,hpp}`.

Array positions are ordered antenna offsets in meters, with finite positive
wavelength in meters. Use the same `ArrayGeometry` for ordinary and virtual
arrays. Centering is an explicit operation. Keep the supplied element order
and origin when comparing steering with measured channels.

The canonical local axes are X forward, Y left and Z up. Positive azimuth
turns from X toward Y, and positive elevation points up from the horizon.
The ENU angle preset interprets compass azimuth from North toward East in
an East, North, Up basis. The NED presets use the downward axis for positive
elevation. These are angle-label conversions. To use another physical frame,
express the positions and the directions in a common frame before steering.

Host scan grids flatten in azimuth-major order with elevation varying
fastest. The forward direction-cosine hemisphere is
`(sqrt(1-u²-v²), u, v)`. Coordinates outside the visible disk have zero
direction and validity zero. Conversion permits boundary roundoff of up to 32
machine epsilons in the squared radius and clamps it to the rim.
Angular conversion uses zero azimuth at an exact pole. Grid axes must be finite
and within the selected
parameter domain. The inverse marks backward directions invalid in this preset.

## Geometric queries

The ULA builder follows an explicit unit axis. The rectangular builder uses
Y as the fast axis and Z as the slow axis. Both C++ builders allow the origin
to be omitted, in which case it is zero. Aperture classification checks
physical positions and recognizes rotated lines and filled Cartesian rectangles.
Irregular and coincident arrays remain usable for steering. Automatic
subarray selection keeps the first coincident channel and accepts filled
rotated linear arrays. For other inputs it searches axis-aligned planes for
the largest filled line or rectangle, including non-unit pitches. Auxiliary points can remain
outside the selected subarray. Equal counts prefer a rectangle, then the
earliest physical origin in X, Y, Z order, then the smallest original channel
indices in lattice order. Aperture classification reports whether the
channels are already in physical lattice order.
Explicit selection returns original indices in lattice order. The shift query
checks the same nonzero physical translation for each ordered correspondence.
The comparison tolerance is one millionth of the greater of wavelength and
the maximum coordinate span. Spacing beyond half a wavelength can cause
spatial aliasing even when an aperture qualifies geometrically.

## Steering and execution

Steering evaluates `exp(+j 2π dot(position, direction) / wavelength)` and
returns the unconjugated response. Use `(Q, 3)` canonical real directions,
`(Q, C)` complex weights, and `(Q)` byte validity. A nonfinite or non-unit
direction writes zero weights and validity zero. The squared-norm tolerance
is 32 times the machine epsilon of the direction component type.
Geometry and requirements queries run on the host with no CUDA devices.
The checked C and C++ interfaces support positive separated strides and byte
offsets. Complex64 pairs with float32 directions and supplied taps, and
complex128 with float64 directions and supplied taps.

Supplied finite real taps multiply the corresponding channels with unchanged
coefficient amplitudes. Generated windows use the selected window
normalization and follow the physical lattice. A rectangular array uses
the product of the two axis windows. Provide explicit channel weights for
an irregular array or use the untapered form.

With up to 256 channels, steering copies host positions and generated
coefficients into CUDA kernel arguments. Capture retains those values for
replay. The direction, supplied taper, and output tensors must remain alive
for replay and can carry new payload values. Larger arrays stage host
geometry and generated coefficients on the caller stream, may wait during
staging, and reject capture. Empty calls validate and submit no work.

The device angle API lives in the coordinate domain. It accepts input ranks
one through eight, with a trailing coordinate axis and a validity output
matching every leading axis. A single angle pair or direction has scalar
validity.

## Qualification

The host tests qualify geometry, scan conventions, and metadata-only sizing.
A brute-force oracle checks the selected subarray against small apertures
with holes. CUDA fixtures compare complex weights with an analytic plane wave,
exercise permuted and strided layouts and test separable and supplied tapers.
The simulator FMCW fixture compares the generated steering with the phase of
an independently simulated off-boresight return after explicit I/Q conversion.

Holoscan Radar supplies the reference for Cartesian subarray selection and
steering taper separability. cuRF assigns generated weights by physical
lattice position, exposes the compass ENU convention, and accepts explicit
weights on irregular geometry. The simulator stage shares the phase
projection while retaining its existing normalization and upload lifecycle.
