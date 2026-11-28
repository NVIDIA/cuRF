# cuRF examples

Existing FMCW, pulse-Doppler, synthetic-aperture, ocean and plug-in workflows remain
in their workflow directories. See the [examples guide](../docs/examples.md).

[Embedded simulator](embedded-simulator/README.md) holds C++ programs that embed
`curf::Simulator`, built against the installed SDK with the `simulator` component: a closed
loop of pulse-Doppler dwells with moving targets and platform, and one program per kind of
scenario (SAR, FMCW TDM-MIMO, bistatic, land clutter, motion models, terrain, sea clutter,
meshes, a vessel wake, ship motion), each checking its own output.

[Image formation](synthetic-aperture-radar/image_formation/README.md) adds a bounded CPHD-to-image C++20
workflow with standalone formation and a separate autofocus executable. The optional
build requires CPHD. Standalone formation also offers slant-plane output with SICD enabled. It complements the existing simulator examples.

Language integration and synthetic SAR workflow consumers live under
`tests/processing/consumers` and run in source and installed SDK qualification.
