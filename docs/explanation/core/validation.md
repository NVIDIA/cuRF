<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Core SDK qualification

## CPHD slant-plane formation qualification

Independent negative-sign FX histories exercise right and left looks, odd and even grids, off-plane targets, and invalid support. The direct Tx/Rx path is compared with a double-precision DFT and interpolation oracle.

## SICD/NITF qualification

Independent readers cover uncompressed single-segment complex-float32 SICD 1.3.0 and 1.4.0, crop metadata, and device access. File/metadata success does not qualify an imaging algorithm or arbitrary product conformance.

## SAR graph replay qualification

Retained fixed-signature replay is qualified for the documented precision, workspace, and capture routes. Changes to bounds, signature, or payload lifetimes still follow the checked API contract.

## Cartesian frame pairs

The host and CUDA tests cover all 16 pairings among ECEF, ENU, NED, and scene-local frames. Device tests cover mixed frame batches and invalid coordinates. The evidence does not extend to general CRS or vertical-datum conversion.

## Eager SAR qualification

Independent frequency-domain and image oracles compare focused complex pixels and the signed phase for rectangular and Hann apertures. Tests distinguish approximation error, interpolation error, and roundoff. The qualified path requires the documented geometry and frequency sampling.

## Backprojection accuracy and cost

Measurements on GB10 and H100 NVL compare direct FP64 and Taylor profiles. Saved work and approximation error depend on scene extent, standoff, and propagation model. Use the backend limits and diagnostics when choosing a route.

## Detection and clustering

Independent small-array oracles check CFAR thresholds, sparse prefix and capacity handling, and deterministic cluster membership. Calibrated false-alarm results apply to the specified noise model and fit regimes.

## Pulse compression and Doppler

Direct transform and waveform oracles check normalization, physical axes, and range and Doppler output. The coverage includes noncompact storage and fixed-signature replay where documented.

## CPHD format qualification

Independent format interoperability checks cover CPHD 1.1.0 uncompressed FX and TOA and the documented CF8, CI4, and CI2 representations. Image formation uses a narrower subset.

## CPHD image formation evidence

Synthetic focus and autofocus checks compare phase and product geometry with independent references. Real-data observations apply to the tested aperture and profile. These checks do not establish arbitrary-scene accuracy.
