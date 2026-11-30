<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SAR setup, autofocus, and slant-plane products

| Stage | Headers and responsibilities |
| --- | --- |
| Derive geometry or output requirements | [sar_setup.hpp](../../../include/curf/signal/sar_setup.hpp) accepts explicit aperture and grid inputs. Choose a propagation model and check its setup status before executing formation. |
| Generate a slant-plane grid | [sar_slant_plane.hpp](../../../include/curf/signal/sar_slant_plane.hpp) provides the checked `SlantPlaneSetup` owner and pulse-support fields. It derives geometry without running image formation. |
| Estimate phase-gradient autofocus | [autofocus.hpp](../../../include/curf/signal/autofocus.hpp) provides `pga_autofocus` and `PgaRequirements`. Completion produces phase error, sharpness, and termination information. A declined update can still return a valid image. |
| Map estimated phase to samples | [phase_mapping.hpp](../../../include/curf/signal/phase_mapping.hpp) provides `map_pga_phase`; follow the aperture and phase conventions before applying that correction to the history. |
| Write a SICD product | [sicd_slant_plane.hpp](../../../include/curf/io/sicd_slant_plane.hpp) authors metadata for the bounded SICD profile. The file path also requires the optional `cuRF::sicd` component. |

The [SAR workflow reference](sar.md) describes the aperture and phase models.
The [SICD profile](io.md) describes supported product geometry and encodings.

## Setup, ownership, and diagnostics

- [sar_setup.h](../../../include/curf/signal/sar_setup.h) provides
  `curf_derive_sar_product_setup` and `curf_derive_sar_image_setup` for
  geometry and sampling. Product setup requires disjoint diagnostics and
  checks the common frequency-axis error bound. The effective-centre model
  also checks the midpoint contribution. Explicit Tx/Rx takes no effective
  positions output. Inspect diagnostics on a numerical model refusal.
- [sar_slant_plane.h](../../../include/curf/signal/sar_slant_plane.h) resolves
  a slant-plane setup from aperture inputs, with host float64 timing,
  positions, velocities and frequency bounds where required. The C++ owner
  releases the setup at destruction. C callers use
  `curf_sar_slant_plane_destroy`. Geometry and per-pulse support have the
  setup lifetime when accessed through borrowed views.
- [autofocus.h](../../../include/curf/signal/autofocus.h) operates on one
  complex64 or complex128 rank-two image. Phase error is a real azimuth vector
  in sample component precision. Optional sharpness is float64 and termination
  is a device int32 separate from the host return. Exact corrected-image
  aliasing is supported. Other output overlap is refused. Run outside graph
  capture because the algorithm synchronizes for host decisions.
- [phase_mapping.h](../../../include/curf/signal/phase_mapping.h) maps the
  estimated phase to physical pulse coordinates before correction. Keep the
  original aperture order and the stated sign convention.

## Setup and execution entry points

| Task | C / C++ entry points |
| --- | --- |
| Initialize the request | `curf_sar_product_request_default` / `make_sar_product_request` and `curf_sar_image_request_default` / `make_sar_image_request` |
| Assess midpoint error or full setup | `curf_assess_affine_backprojection` / `assess_affine_backprojection` and `curf_assess_sar_setup` / `assess_sar_setup` |
| Prepare aperture geometry | `curf_prepare_midpoint_sar_aperture` / `prepare_midpoint_sar_aperture` and `curf_derive_uniform_pga_setup` / `derive_uniform_pga_setup` |
| Resolve and inspect the slant plane | `curf_sar_slant_plane_request_default` / `make_slant_plane_request`. Use `curf_sar_slant_plane_resolve`, `curf_sar_slant_plane_get`, and `curf_sar_slant_plane_destroy` in C or `SlantPlaneSetup` and `view()` in C++. |
| Project between world and image coordinates | `curf_sar_slant_plane_to_image` / `project_to_image` and `curf_sar_slant_plane_to_height` / `project_to_height` |
| Size optional autofocus outputs | `curf_pga_autofocus_requirements` / `pga_autofocus_requirements` uses host metadata. The sharpness trace has `max_iterations + 1` float64 entries. Int32 `accepted_iterations` and `curf_pga_termination` report accepted steps and the numerical stop reason separately from host status. |
| Apply valid FX support | `curf_sar_mask_fx` / `mask_sar_fx` in [the checked C SAR interface](../../../include/curf/signal/sar.h) and [C++ wrapper](../../../include/curf/signal/sar_processing.hpp) zeros samples in place outside each pulse's half-open valid interval. |
| Remove a spatial carrier | `curf_sar_center_spatial_carrier` / `center_sar_spatial_carrier` modifies the complex image in place using cycles per sample while preserving phase at the reference pixel. |

`curf_map_pga_phase` / `map_pga_phase` interpolates a rank-one unwrapped
float32 or float64 vector onto a rank-one pulse vector of the same dtype.
Positive strides and byte offsets are supported. Keep input and output
disjoint. The supplied coordinates and steps define the physical mapping
in double precision, and every query must fall inside the source span.
Capture fixes the coordinate controls and requires payloads and context
to survive graph retirement.
