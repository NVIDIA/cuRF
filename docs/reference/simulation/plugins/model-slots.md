<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Model slots in shipped stages and models

Every slot below accepts any model that declares the interface and version,
except those in [Slots that accept only the shipped class](#slots-that-accept-only-the-shipped-class).
"opt" is an optional slot, "list" a repeated one. Each stage still checks what it
needs from the model at composition (for example PD range-Doppler requires a
timeline that reports `uniform_pri`); the plug-in pages state those checks.

Stage slots (names, interfaces, versions and the `optional` and `repeated`
flags from `curf-run --describe`):

| Stage | Slot: interface (version) |
| --- | --- |
| `curf.simulation.stage.schedule` | `timeline`: ITimeline (1.0); `platform`: IKinematics (1.0); `array`: IArrayGeometry (1.0), opt; `receiver_platform`: IKinematics (1.0), opt |
| `curf.simulation.stage.scatter` | `mechanism`: IScatteringMechanism (1.1), list; `tx_antenna`, `rx_antenna`: IAntennaPattern (1.0); `propagation`: IPropagation (1.0); `timeline`: ITimeline (1.0) |
| `curf.simulation.stage.synthesize` | `waveform`: IWaveform (1.0); `timeline`: ITimeline (1.0); `tx_pattern`, `rx_pattern`: IAntennaPattern (1.0), opt |
| `curf.simulation.stage.receive` | `effects`: IReceiverEffect (1.0), list |
| `curf.dsp_pc_rd.pulse_compression`, `curf.dsp_pc_rd.range_doppler` | `waveform`: IWaveform (1.0); `timeline`: ITimeline (1.0) |
| `curf.dsp_fmcw_fft.range_fft`, `curf.dsp_fmcw_fft.doppler_fft` | `timeline`: ITimeline (1.0), opt; `waveform`: IWaveform (1.0), opt |
| `curf.dsp_beamforming.beamforming` | `array`: IArrayGeometry (1.0); `timeline`: ITimeline (1.0) |
| `curf.ocean_surface.probe` | `sea`: IEnvironmentModel (1.0) with `kEnvElevation` |
| `curf.simulation.sar.image`, `curf.simulation.sar.image_td` | `timeline`: ITimeline (1.0); `waveform`: IWaveform (1.0); `reference`: ISarImageReference (1.0), shipped class only |
| `curf.simulation.io.block_writer` | `waveform`: IWaveform (1.0); `timeline`: ITimeline (1.0); `reference`: ISarImageReference (1.0), opt, shipped class only |

`curf.dsp_cfar.cfar`, `curf.dsp_cluster.detection_cluster`, `curf.dsp_mti.mti`,
`curf.dsp_fmcw_fft.rx_combine`, `curf.signal_io.signal_writer` and
`curf.signal_io.detection_writer` have no model slots.

Model slots (from `curf-run --describe`; "shipped class only" and the capability notes come from the binding code):

| Model | Slot: interface (version) |
| --- | --- |
| `curf.simulation.timeline` | `waveform`: IWaveform (1.0), opt (bound for a dechirped timeline) |
| `curf.simulation.platform.oscillation` | `base`: IKinematics (1.0) |
| `curf.simulation.platform.seakeeping` | `base`: IKinematics (1.0); `sea`: IEnvironmentModel (1.0), must also implement `IWaveComponents`; `timeline`: ITimeline (1.0) |
| `curf.simulation.scene.points` | `kinematics`: IKinematics (1.0), opt, list |
| `curf.simulation.rcs.forward_scatter` | `base`: IRcsModel (1.2) |
| `curf.simulation.scattering.points` | `scene`: IPointScene (1.1); `rcs`: IRcsModel (1.2) |
| `curf.land_clutter.clutter` | `timeline`: ITimeline (1.0); `waveform`: IWaveform (1.0) |
| `curf.terrain.clutter` | `terrain`: IEnvironmentModel (1.0), shipped class only; `timeline`: ITimeline (1.0); `waveform`: IWaveform (1.0); `platform`: IKinematics (1.0), opt; `objects`: IKinematics (1.0), opt, list, shipped class only; `meshes`: IComplexSceneMesh (1.0), opt, list |
| `curf.terrain.placement` | `terrain`: IEnvironmentModel (1.0) with `kEnvElevation`, shipped class only |
| `curf.sea_clutter.ocean` | `sea`: IEnvironmentModel (1.0) with the sea fields it samples; `hulls`: IComplexSceneMesh (1.0), opt, list |
| `curf.wake.vessels` | `sea`: IEnvironmentModel (1.0); `vessels`: IComplexSceneMesh (1.0), opt, list; `timeline`: ITimeline (1.0) |
| `curf.complex_scene.mesh` | `kinematics`: IKinematics (1.0), opt, list |
| `curf.complex_scene.points`, `curf.complex_scene.po` | `scene`: IComplexSceneMesh (1.0), shipped class only |
| `curf.complex_scene.sbr` | `scene`: IComplexSceneMesh (1.0), shipped class only; `timeline`: ITimeline (1.0); `platform`: IKinematics (1.0) |
| `curf.complex_scene.table` | `scene`: IComplexSceneMesh (1.0), shipped class only; `timeline`: ITimeline (1.0); `platform`: IKinematics (1.0); `waveform`: IWaveform (1.0) |
| `curf.complex_scene.scene_sbr` | `meshes`: IComplexSceneMesh (1.0), list, shipped class only; `surface`: IEnvironmentModel (1.0), opt; `timeline`: ITimeline (1.0); `platform`: IKinematics (1.0) |

`IComplexSceneMesh` is an interface ID with no class of that name. Composition
checks the ID and version; the consuming model's `bind`, which also runs at
composition (so `--validate` reaches it), then casts each bound model to the
public `IRigidMesh` (`curf/simulation/interfaces.hpp`) and refuses one that does
not implement it. A plug-in model that declares `"IComplexSceneMesh"` 1.0 and
implements `IRigidMesh` passes that cast in the `hulls`, `vessels` and terrain
`meshes` slots. Each consumer then adds its own conditions:

| Slot | Conditions after the cast | Code |
| --- | --- | --- |
| `hulls` of `curf.sea_clutter.ocean` | The build has the complex-scene tracer (OptiX). The mesh has triangles and no open edges. If `mesh_kinematics()` implements `IEnvironmentSource`, its sea has the same root as the clutter's sea. | `src/simulation/sea_clutter/hulls/hull_masks.cpp`, `HullMasks::bind`, `HullMasks::prepare` |
| `vessels` of `curf.wake.vessels` | Each entry of the `vessels` parameter names, by `mesh_id`, exactly one bound mesh's `mesh_label()`. If `mesh_kinematics()` implements `IEnvironmentSource`, its sea has the same root as the wake's base sea. | `src/simulator/plugins/wake/model/wake_model.cpp`, `WakeModel::bind`, `WakeModel::check_vessel_seas` |
| `meshes` of `curf.terrain.clutter` | The build has the tracer. The mesh has triangles and no open edges. `mesh_kinematics()` is a shipped `curf.terrain.placement` model on the clutter's terrain that is also bound in the clutter's `objects` slot, so a plug-in mesh needs a kinematics slot of its own bound to such a placement. | `src/simulator/plugins/terrain/mechanism/mesh_shadows.cpp`, `MeshShadows::bind` |

The ctests `wake.model.*` (`tests/wake/model_test.cpp`) bind a test-only
`IRigidMesh` class (`FakeMesh`, `tests/wake/fakes.hpp`) to an
`curf.wake.vessels` model created from the shipped wake plug-in. No test binds a
non-shipped mesh in the `hulls` or terrain `meshes` slots.

## Slots that accept only the shipped class

These slots look like plug points but cast the bound model to a private shipped
class or interface and refuse anything else at setup:

| Slot | Accepts only | Refusal |
| --- | --- | --- |
| `reference` of `curf.simulation.sar.image`, `curf.simulation.sar.image_td` | `curf.simulation.sar.matched_fd`, `curf.simulation.sar.matched_td` | "SAR reference needs the installed reference model" (`bind_sar_reference`, `src/simulator/plugins/simulation/sar/matched_reference.cpp`). `ISarImageReference` has no public interface class. |
| `reference` of `curf.simulation.io.block_writer` | the same two models | "SAR reference is not sealed" (`match_sar_reference`, same file), on the first block rather than at setup |
| `scene` of `curf.complex_scene.points`, `.po`, `.sbr`, `.table` | `curf.complex_scene.mesh` | "complex scene mechanism needs a complex_scene mesh model" (`src/simulator/plugins/complex_scene/stage/mechanism.cpp`) |
| `meshes` of `curf.complex_scene.scene_sbr` | `curf.complex_scene.mesh` | "complex scene scene_sbr meshes must be complex_scene meshes" (`src/simulator/plugins/complex_scene/stage/scene_mechanism.cpp`) |
| `terrain` of `curf.terrain.clutter` | `curf.terrain.surface` | "terrain clutter needs curf.terrain.surface in its terrain slot" (`src/simulator/plugins/terrain/mechanism/clutter_mechanism.cpp`) |
| `objects` of `curf.terrain.clutter` | `curf.terrain.placement` on the clutter's terrain | "terrain clutter objects must be curf.terrain.placement models on the clutter's terrain surface" (same file) |
| `terrain` of `curf.terrain.placement` | `curf.terrain.surface` | "placement terrain must be curf.terrain.surface" (`src/simulator/plugins/terrain/placement/placement_model.cpp`) |

The terrain slots cast to the plug-in's private interfaces `ITerrainLayers` and
`ITerrainObject` (`src/simulation/terrain/layers/terrain_layers.hpp`,
`src/simulation/terrain/mechanism/terrain_object.hpp`), which are not installed. This
list covers every cast of a bound model to a class or interface outside the public
headers in `src/simulator/plugins/`.

## Other limits of the shipped binders

- The receive stage refuses an effect whose `describe()` changes the domain or
  the dtype ("receive effects may not change the domain or dtype",
  `src/simulator/plugins/simulation/receiver/receive_stage.cpp`), although
  `IReceiverEffect` allows a dtype change.
- The scatter stage requires `IScatteringMechanism` 1.1; a 1.0 mechanism is
  refused at composition. A mechanism provides truth only when it sets
  `kMechanismProvidesTruth` in `ModelInfo::capabilities`. With truth enabled, a
  scatter stage needs at least one such mechanism, so a pipeline whose mechanisms
  provide no truth needs `execution.truth_enabled: false`
  (`src/simulator/plugins/simulation/synthesis/scatter_stage.cu`).
