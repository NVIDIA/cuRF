<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Cartesian geometry and reference surfaces

Status: implemented bounded host/GPU contracts. See [host transform records](../../include/curf/coordinates/transform.h), [device application](../../include/curf/coordinates/transform_device.h), [frame metadata](../../include/curf/coordinates/frame.h), [surface values](../../include/curf/coordinates/surface.h).

## Frames and precision

ECEF, anchored ENU, anchored NED and explicitly oriented scene-local frames support all 16 source/destination family pairs, including distinct origins. A descriptive CoordinateFrame is not itself a complete numerical transformation. Standard ENU/NED anchors use the declared WGS84 near-surface origin domain (ellipsoidal height +/-100 km); transformed points have no implied local-radius restriction. Scene-local origins are finite explicit ECEF positions, with right-handed orthonormal basis rows within 1e-12 and no repair, scaling or shear.

Positions translate and rotate; vectors rotate only. Controls/evaluation are double with conditioned origin differences; GPU input/output component precision can independently be float32/64. Float ECEF input cannot regain lost coordinate bits. Epoch labels are structurally validated/copied, not converted or proven physically equivalent. Callers supply compatible datum/instant semantics.

Host scalar constructors/validators/transforms are synchronous allocation-free values with output preservation on failure. Their pure headers need no CUDA, DLPack or MatX. Inverse/composition require matching complete intermediate numerical definitions, not merely equal frame tags. At poles longitude defines ENU axes; documented axial-origin conventions apply.

## GPU application

GPU transforms accept the documented rank 1–8 point/vector tensors with final extent three, positive injective strides/offsets and disjoint caller outputs. Mandatory disjoint uint32 scalar numerical status is cleared each call; nonfinite input/result and finite narrowing overflow use distinct bits, and affected triples are zero placeholders, not valid measurements. CUDA submission failure remains separate.

The shared MatX point executor performs no payload allocation/upload or host synchronization. Scalar controls are captured by value, while payload/status/context survive completion and graph retirement. Qualified replay/clones after host-value/descriptor destruction do not broaden a backprojection backend's precision or approximation domain.

## Grids, placement and surfaces

Affine/polar grid values, explicit point generation, tile offsets and WGS84 constant-ellipsoidal-height reference surfaces are independently useful. Nominal local chart spacing is not exact geodesic spacing, and a reference-height surface is not a DEM. Placement uses compatible physical origins/bases and explicit alignment tolerances, including supported nonorthogonal grids; canvas allocation/copy/cadence remains application policy.

Whole-row scrolling belongs to the retained regular-grid contract. It preserves overlap, zeroes new rows and disables subtraction after nonzero scroll until reset/replacement. It does not imply curved/explicit-point scrolling or terrain reprojection.

## Evidence and limits

Source transform qualification and performance results are dated inherited evidence; no new GPU checks were run for this documentation transfer.

Reconciling the existing geometry and new propagation combinations are planned work. DEM/vertical datums, geographic tensor transforms, general map projections, epoch/leap-second conversion and arbitrary CRS integration remain outside this bounded completion. Coordinate success is not geolocation, terrain or image-accuracy certification.
