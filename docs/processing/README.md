<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Callable processing contracts

These guides describe the implemented standalone processing profile. They distinguish the checked C11/DLPack and header-only C++20 interface from existing native lease/status APIs. Numerical implementation belongs in cuRF; neither interface requires Holoscan scheduling.

Start with the [callable API map](../api/callable-domains.md) to select components,
headers and the supported native/checked boundary before following these guides.
The [bounded SAR source profile](source-release.md) collects the release subset,
build requirements and explicit qualification limits.

The Holoscan-derived checked profile is the official bounded public DSP implementation.
Simulator-origin DSP remains preliminary and internal: its headers are not installed
and it has no exported CMake target; availability is not public-readiness approval.

1. [Foundation and API boundaries](foundation.md): entry points, precision, descriptors, diagnostics, ownership and completion.
2. [Tensor and optional MatX arguments](tensors.md): independent per-argument export ownership and mixed calls.
3. [SAR](sar.md) and [backprojection strategies](backprojection.md): compression, formation, retained state, setup, autofocus and replay restrictions.
4. [Cartesian geometry](coordinates.md): existing host/GPU position/vector transforms, surfaces and limits.
5. [CPHD and I/O boundaries](io.md): existing encodings/domains, authoring, metadata and format versus imaging semantics.
6. [Validation](validation.md): exact historical destination results and open qualifications.

Planned processing families are not installed signatures; a header is not independent proof of numerical accuracy. Existing [native callable domains](../api/callable-domains.md), [simulation](../architecture/native-domains.md) and optional simulator remain available.

[Subspace angle estimation](subspace.md) covers MUSIC, Root-MUSIC, ESPRIT,
scan selection, and rank-one residuals.

[Detection, sparse access, grouping and packed I/Q](detection.md) describes
CFAR calibration, device-count composition and the qualified CUDA profile.

## Maintenance

A change affecting public behavior updates the relevant contract, API/status entry, numerical/resource limitations and evidence in the same review. New named APIs state whether they concretize a planned family or add scope. Explain deviations in plain language before references. Documentation checks do not replace numerical, interoperability, capture or installed-consumer qualification. Markdown is authoritative; this transfer adds no HTML renderer or website.

The [independent spectral stages](spectral.md) document the implemented F1 slice,
its numerical/layout conventions and remaining qualification gates.

[Reference chirps and physical axes](fmcw-generation.md) describe explicit F1
coefficient preparation, sign conventions and eager-only staging behavior.

[Conventional pulse compression and Doppler](pulse-doppler.md) describes sampled references,
lag selection and the checked pulsed processing workflow.

[Physical velocity notch](velocity-notch.md) documents axis validation, gain and
per-item status behavior for the independent F1 notch stage.

The [F1 qualification record](f1-qualification.md) collects the independent stage,
consumer, capture and local platform evidence and remaining delivery gates.

The [F2 qualification record](f2-qualification.md) collects independent
scheduled TDM and snapshot tests, relocated consumer checks and staging measurements.

[Standalone FMCW DDM](ddm.md) covers signed linear-band separation, folded
power, explicit code correlation and fold-aware snapshots.

[Array geometry and steering](steering.md) documents aperture selection, angle
conventions, tapers and checked CUDA steering.
[Covariance and spatial conditioning](covariance.md) covers masked second
moments, aperture smoothing, mirror averaging, and diagonal loading.
[Eigensystems and EFT](eigensystem.md) covers Hermitian covariance
decomposition and calibrated source counting.

[Beamforming and MVDR](beamforming.md) covers complex projection, Bartlett
power, and functional and prepared Capon solves.

The [F3 qualification record](f3-qualification.md) maps the spatial processing
routes to numerical, statistical and installed-consumer evidence.
