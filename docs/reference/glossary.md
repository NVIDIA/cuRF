<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Glossary

| Term | Meaning in cuRF |
| --- | --- |
| Backprojection | SAR image formation that samples and coherently sums a collection's range profiles at delays predicted for each image point. |
| Carrier | A simulation record describing a return contribution, carrying the geometry and complex amplitude used by synthesis. |
| CFAR | Constant false alarm rate detection, using local or calibrated background estimates. |
| Collection | A set of transmissions and receive windows generated or represented by one radar acquisition. |
| CPHD | Compensated Phase History Data, a format for phase-history samples and their collection metadata. |
| CPI | Coherent processing interval, the group of pulses or ramps used together for coherent processing. |
| DDM | Doppler division multiplexing, which separates coded transmit channels in slow time. |
| DLPack | An interchange format whose tensor descriptor carries type, shape, strides, and device. |
| Dwell | One scheduled acquisition of an embedded simulator. It has its own timing, geometry, and output IQ. |
| IQ | Complex signal samples with in-phase and quadrature components. |
| MatX | A CUDA tensor library with an optional cuRF argument adapter. |
| Model | A configurable simulation object implementing a physical or signal-processing behavior a stage can call. |
| MUSIC / ESPRIT | Subspace methods for estimating source directions from array observations. |
| MVDR | Minimum variance distortionless response beamforming. |
| PGA | Phase-gradient autofocus for estimating phase error in SAR data. |
| PVP | CPHD per-vector parameters, such as sampling and antenna positions. |
| Re-arm | Prepare an already configured pipeline for another collection by updating state under the stage and model re-arm contracts. |
| Restage | Apply an update to a prepared pipeline's configured collection before its first block runs, without starting the next collection. |
| Scatterer table | A file of scattering centers baked from a mesh over a grid of look directions, which a table mesh reads in place of ray tracing. |
| SICD | Sensor Independent Complex Data, an image format that carries complex SAR samples and product geometry. |
| Slot | A named stage or model input that binds a model implementing a particular interface. |
| SRP | Scene reference point used to describe collection geometry. |
| Stage | A pipeline operation that consumes or produces contract records during simulation or processing. |
| TDM | Time division multiplexing, which separates transmit channels by scheduled firings. |
| Tensor | A typed multidimensional view of an allocation, described by shape, strides, device, and offset. |
