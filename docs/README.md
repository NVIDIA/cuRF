# cuRF C++ SDK documentation

These pages describe the standalone radar simulation and processing SDK and its examples.
Native C++20/CUDA interfaces coexist with the narrow C11/DLPack and checked C++20 processing
interface; their ownership, errors and dependencies differ explicitly.

## Choose a workflow

| To | Start here |
| --- | --- |
| Run a shipped scenario | [Build and run](getting-started.md), then [choose an example](examples.md). |
| Embed a simulator in a C++ application | [Embedded simulator](simulator/embedded-interface.md) and [configuration guide](simulator/config-guide.md). |
| Process or read samples from an application | [Callable API map](api/callable-domains.md) and [processing guides](processing/README.md). |
| Add a simulator stage or model | [Plug-in packaging](extending/plugin-packaging.md) and the [extension guides](#extending). |

## Processing contracts

- [Implemented processing reading order](processing/README.md): callable boundaries, tensors, SAR, coordinates and CPHD.

## Native SDK organization

- [Callable architecture](architecture/native-domains.md)
- [Callable C++ API map](api/callable-domains.md)
- [Optional simulator](simulator/README.md)
- [Stage 1 migration](extending/stage-1-migration.md)

## Running scenarios

- [getting-started.md](getting-started.md): How do I build and install the SDK, run one shipped scenario, and read what it prints and writes?
- [examples.md](examples.md): What does each shipped example show, which plug-ins does it need, and how do I validate and run it?
- [simulator/pipeline-from-code.md](simulator/pipeline-from-code.md): How do I build a pipeline and its run context in C++ as a tree of SI values, without YAML, and run it through a `Session` or `Composition`?
- [simulator/embedded-interface.md](simulator/embedded-interface.md): How do I embed a pulse-Doppler (monostatic or bistatic), SAR or FMCW simulator in my C++ program, over point targets, land clutter, terrain, the sea, meshes, vessel wakes and ship motion, update targets, platforms and radar between dwells, and get each dwell's raw IQ (and, for SAR, the collection description that image formation needs), with `curf::Simulator`?
- [simulator/config-guide.md](simulator/config-guide.md): What does every `curf::Simulator` input mean in plain language (units, defaults, typical values, when each is needed, common mistakes), and how do I fill a `sim::SimulatorConfig` for each kind of scenario?

## Understanding the models

- [architecture.md](architecture.md): How does a scenario become detections or an image, what are stages, models and contracts, and which parts can be replaced?
- [conventions.md](conventions.md): Which frames, units, time bases, sign and phase conventions, array layouts and bin sampling rules does every page assume, and which naming, layout and comment rules does the source follow?
- [physics/signal-synthesis.md](physics/signal-synthesis.md): How are scattering carriers turned into receiver-input samples (delay, Doppler, link scaling, coherent sum), and what does the closed synthesis stage not model?
- [physics/waveforms-and-processing.md](physics/waveforms-and-processing.md): Which waveforms exist, how are PD and FMCW signals compressed, Doppler-processed, beamformed and detected, and how are CPIs split into blocks?
- [physics/sar-imaging.md](physics/sar-imaging.md): How are stepped-frequency and fast-time SAR collections focused into an image, and how accurate is the image?
- [physics/bistatic.md](physics/bistatic.md): How is a pulse-Doppler collection with separate transmitter and receiver platforms modeled, including the direct path and forward scatter?
- [physics/antenna-and-propagation.md](physics/antenna-and-propagation.md): Which antenna patterns, polarization projection, propagation models, target RCS fluctuation and receiver noise are applied between transmitter and receiver input?
- [physics/receiver-hardware.md](physics/receiver-hardware.md): What does the receive chain do to the echo (gate, STC, noise, filter, gain, IQ errors, ADC, blanking), and in which order?
- [physics/ocean-surface.md](physics/ocean-surface.md): How is the open-ocean surface generated and evolved (spectrum, choppiness, second order, tile cascade)?
- [physics/sea-clutter.md](physics/sea-clutter.md): How is sea clutter computed from a sea surface, how is its mean calibrated to empirical models, and how are its Doppler and speckle modeled?
- [physics/wake.md](physics/wake.md): How are ship wakes (Kelvin waves, surfactant film, bubbles, foam) added to a sea, and how is the Kelvin amplitude calibrated?
- [physics/ship-motion-and-ship-sea.md](physics/ship-motion-and-ship-sea.md): How do ships move on tracks and in waves, and how are hull–sea paths and clutter masking under hulls computed?
- [physics/terrain.md](physics/terrain.md): How is rural terrain for SAR generated, and how is its clutter (ground, canopy, trunks, shadow) computed?
- [physics/land-clutter.md](physics/land-clutter.md): How is statistical ground clutter for PD and FMCW computed (reflectivity presets, amplitude statistics, internal motion)?
- [physics/complex-scene-scattering.md](physics/complex-scene-scattering.md): How are radar returns of triangle meshes computed with physical optics, shooting and bouncing rays and diffuse scattering?

## Extending

- [extending/stage-author-guide.md](extending/stage-author-guide.md): How do I write, register, test and substitute a processing stage?
- [extending/model-author-guide.md](extending/model-author-guide.md): Which model interfaces exist, how do I write and register a model, and which slots of the shipped stages accept a plug-in model?
- [extending/plugin-packaging.md](extending/plugin-packaging.md): How do I build a plug-in against the installed SDK, what does the loader check, and what do its errors mean?
- [extending/collection-and-rearm.md](extending/collection-and-rearm.md): How does a collection start, and what must a stage or model implement to follow a Session re-arm to the next dwell?
- [core-api.md](core-api.md): What does the core library offer a stage or model author (memory pool, leases, streams, tensors, random numbers)?

## Reference

- [cli-reference.md](cli-reference.md): What does each `curf-run` option do, which exit codes and messages can it give, and how are plug-ins loaded?
- [scenario-reference.md](scenario-reference.md): What is every key of a pipeline config, a scenario and the C++ run-context document, and how does a scenario expand?
- [contracts.md](contracts.md): What does each data block passed between stages contain, field by field?
- [api-reference.md](api-reference.md): Which library and header holds each public declaration, and how do I build the generated API reference?
- [build-reference.md](build-reference.md): What does every CMake option do, what does configure check, which components are optional, and which developer targets exist?
- [validation.md](validation.md): What has been validated, against what reference, by which test, with what result?
- [limitations.md](limitations.md): What are all the known limits, and where is each one explained?

Plug-in pages: what each plug-in registers, its ports, parameters, how to enable it, its cost, limits and tests.

- [docs/plugins/simulation.md](plugins/simulation.md): Which stages and models make up the simulation chain (schedule, scatter, synthesize, receive, SAR imaging, writer) and what are their parameters?
- [docs/plugins/radio.md](plugins/radio.md): What does the shared radio library provide to plug-ins (array geometry, phase codes, ramp laws, processing axes, tapers)?
- [docs/plugins/dsp.md](plugins/dsp.md): Which signal-processing algorithms does the dsp library offer, and how do I call them outside a pipeline?
- [docs/plugins/receiver_hw.md](plugins/receiver_hw.md): How do I enable and configure the STC, filter and ADC receiver effects?
- [docs/plugins/dsp_pc_rd.md](plugins/dsp_pc_rd.md): How do pulse compression and range-Doppler processing work, and what are their parameters?
- [docs/plugins/dsp_fmcw_fft.md](plugins/dsp_fmcw_fft.md): How do the FMCW range FFT, Doppler FFT and receive-channel combine stages work?
- [docs/plugins/dsp_beamforming.md](plugins/dsp_beamforming.md): How does the phase-steering beamformer combine array channels into one beam?
- [docs/plugins/dsp_mti.md](plugins/dsp_mti.md): What does the three-pulse MTI canceller do, and where can it be used?
- [docs/plugins/dsp_cfar.md](plugins/dsp_cfar.md): How does the cell-averaging CFAR detector work, and what are its parameters?
- [docs/plugins/dsp_cluster.md](plugins/dsp_cluster.md): How does the DBSCAN detection clustering stage group detections?
- [docs/plugins/signal_io.md](plugins/signal_io.md): Which files do the signal and detection writers produce, and how are they laid out?
- [docs/plugins/ocean_surface.md](plugins/ocean_surface.md): How do I configure the open-ocean sea, the explicit-wave sea and the probe stage?
- [docs/plugins/sea_clutter.md](plugins/sea_clutter.md): How do I configure the sea-clutter mechanism and bind its sea and hulls?
- [docs/plugins/wake.md](plugins/wake.md): How do I configure ship wakes over a base sea?
- [docs/plugins/terrain.md](plugins/terrain.md): How do I configure the terrain surface, its clutter and object placements?
- [docs/plugins/land_clutter.md](plugins/land_clutter.md): How do I configure land-clutter regions for PD and FMCW scenes?
- [docs/plugins/land_physics.md](plugins/land_physics.md): What does the shared land-clutter library hold, and which tests check it?
- [docs/plugins/complex_scene.md](plugins/complex_scene.md): How do I configure meshes and the `points`, `po`, `sbr` and `scene_sbr` mechanisms?

## Reading order

**Radar engineer who configures and runs shipped scenarios:**

1. [getting-started.md](getting-started.md)
2. [examples.md](examples.md)
3. [scenario-reference.md](scenario-reference.md) and [cli-reference.md](cli-reference.md)
4. [conventions.md](conventions.md)
5. The physics pages for the scenes you run, starting with [signal synthesis](physics/signal-synthesis.md) and [waveforms and processing](physics/waveforms-and-processing.md)
6. [validation.md](validation.md) and [limitations.md](limitations.md)
7. The plug-in pages, as a parameter reference

**Developer who replaces or adds a stage or model:**

1. [getting-started.md](getting-started.md)
2. [architecture.md](architecture.md)
3. [conventions.md](conventions.md) and [contracts.md](contracts.md)
4. [extending/plugin-packaging.md](extending/plugin-packaging.md) and [build-reference.md](build-reference.md)
5. [extending/stage-author-guide.md](extending/stage-author-guide.md) or [extending/model-author-guide.md](extending/model-author-guide.md)
6. [core-api.md](core-api.md) and [extending/collection-and-rearm.md](extending/collection-and-rearm.md)
7. The plug-in page of the stage or model you replace, and [limitations.md](limitations.md#parts-that-cannot-be-replaced)

## Callable processing and native CPHD

- [Bounded SAR processing](processing/sar.md): C11/DLPack and checked C++ entry points,
  dependency/compatibility changes, resource contracts and native CPHD.
- [Backprojection profiles](processing/backprojection.md): arithmetic and accuracy limits.
- [Processing validation](processing/validation.md): destination qualification results and limits.
