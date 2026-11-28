<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Bounded callable SAR processing

The C11/DLPack processing surface adds windows, conditioning, frequency-history range
compression, explicit sampling, configurable backprojection, retained image accumulation,
SAR setup, Cartesian/reference-height geometry, PGA and phase transfer. Existing simulator
image formation, PD/FMCW processing, physical simulation and raw-product I/O remain available.
The simulator shares the imported window generation, compact FFT planner and SAR
compression conventions.

## Build and package targets

Build the SDK with MatX 1.1.0 (`MATX_DISABLE_CUB_CACHE` enabled), CCCL 3.3.4,
64-bit MatX indices, GCC 13 and CUDA 13. The dependency probe enforces the cache
setting required by the normalization capture qualification.
Use one matching dependency prefix; do not allow an older MatX in a CCCL include root.
Native view/DSP admission limits retain their existing bounded 32-bit profiles. Existing
applications and external model/stage plug-ins must rebuild; SDK configuration identities
and plug-in index-width checks distinguish the new baseline.

```sh
cmake -S . -B build/processing \
  -DCMAKE_PREFIX_PATH='<matching dependencies>' \
  -DCURF_CUDA_ARCHITECTURES='<explicit architectures>' \
  -DCURF_BUILD_SIMULATOR=OFF -DCURF_BUILD_TESTS=OFF \
  -DCURF_BUILD_PROCESSING_TESTS=ON -DCURF_BUILD_CPHD=ON \
  -DCURF_BUILD_IMAGE_FORMATION=ON
cmake --build build/processing --parallel 2
cmake --install build/processing --prefix '<SDK>'
ctest --test-dir build/processing -L processing --output-on-failure
```

The final command includes GPU and sanitizer tests and needs the shared GPU reservation.
The roughly 52 GB stress case is not enabled or authorized by this integration.
CPHD additionally requires tinyxml2 11.0.0; disabled CPHD declarations do not promise a
linked implementation. Examples/benchmarks remain opt-in. Simulator-disabled processing
tests are independent of the simulator test suite.

Ordinary consumers use `find_package(cuRF CONFIG REQUIRED COMPONENTS processing)`
and `cuRF::processing` (or the compatible `cuRF::curf` facade). CPHD uses the
`cphd` component and `cuRF::cphd`. These narrow components do not discover MatX.
Explicit `matx` component/target opts into header-only producer integration. Existing
`signal`, `coordinates` and `io` facades also expose these additions and keep their native
dependencies and targets. There is one root SDK package and installation/export system.

## Headers and explicit boundaries

| Capability | C entry | Checked C++ entry |
| --- | --- | --- |
| Borrowed tensors, contract and diagnostics | `curf/curf.h`, `tensor.h`, `abi.h`, `error.h` | `curf/curf.hpp`, `tensor.hpp`, `tensor_argument.hpp` |
| SAR compression and formation | `curf/signal/sar.h` | `curf/signal/sar_processing.hpp` |
| Retained image | `curf/signal/accumulator.h` | `curf/signal/accumulator.hpp` |
| Windows and conditioning | `curf/signal/window.h`, `conditioning.h` | Corresponding `.hpp` headers |
| Setup, autofocus and phase transfer | `curf/signal/sar_setup.h`, `autofocus.h`, `phase_mapping.h` | Corresponding `.hpp` headers |
| Affine image grid/frame epoch | `curf/coordinates/grid.h`, `epoch.h` | `curf/coordinates/image_grid.hpp`, `frame_epoch.hpp` |
| Coordinates and reference-height surfaces | `curf/coordinates/transform.h`, `surface.h`, `lattice.h` | Corresponding `.hpp` headers |
| CPHD read/write | `curf/io/cphd.h`, `cphd_writer.h`, `cphd_metadata.h` | Corresponding `.hpp` headers |
| Optional MatX tensors | Borrowed DLPack descriptors | `curf/interop/matx.hpp` |

Native `coordinates/grid.hpp` and `coordinates/epoch.hpp` remain distinct value APIs.
Preliminary SAR launch helpers now live privately under `src/signal/sar/two_leg/`.
`TensorView`, `Status`, `Epoch`, `GridSpec`, native leases and new DLPack/frame records
are not layout-compatible promises. Convert fields/units explicitly after validating
semantics. Header-only C++ conveniences check the installed C-contract fingerprint before
layout-dependent access; mismatched binaries fail rather than interpreting different records.
Inputs borrow payloads; tensor descriptors/producer export owners retain metadata/reference
ownership only. The caller retains payload storage until stream completion. The shared
TensorInput/TensorOutput adapter serves all operations; there are no per-operation MatX
overloads or framework dependencies in ordinary public headers.

## Scientific meaning

Compression maps complex frequency history `[pulses,N]` to `[pulses,K]`, including admitted
leading pulse groups. Input is negative phase. It moves stored frequency `floor(N/2)` to
DC, inserts middle padding, applies the inverse FFT and centres the output to match MatX.
Zero differential range falls at bin `(K-1)/2`. For even `K`, a frequency-domain half-bin
phase ramp places zero halfway between the two central samples. Backward, orthogonal and
forward normalization are `1/K`, `1/sqrt(K)` and `1`. Supplied taps keep
their scale; generated symmetric windows have explicit coherent-gain normalization. Native
`radio::Taper` remains unnormalized. Never substitute one policy implicitly.

For compact rank-two input and output with a power-of-two `K` greater than one,
MatX expressions pack the spectrum and apply the alternating phase and
normalization before the inverse FFT. The checked FFT adapter writes directly
into the supplied output tensor. Other lengths and layouts
apply centering and normalization after the transform. Both paths use the same
sampling convention. As with cuFFT's other admitted paths, use numerical bounds
when comparing results across layouts.

Uniform positive frequency step `df` gives reference frequency `f0+floor(N/2)*df`, range
spacing `c/(2*K*df)` and origin `-((K-1)/2)*spacing`. Keep the original bin-zero
coordinate with stored profiles and crops. With the previous checked compressor,
even-length profiles used `-floor(K/2)*spacing`. Backprojection consumes profiles,
Cartesian antenna/reference positions and a regular affine grid or explicit points. The
effective phase centre and explicit Tx/Rx models can be selected for affine grids and explicit points through the checked C and C++ APIs. The configured call supports eight effective-centre
profiles, including MatX TaylorFast, and a bounded Tx/Rx subset. Midpoint/common-axis setup
includes a phase-error assessment for its supported geometry. See the
[backprojection model and backend guide](backprojection.md) for selection, exact sampling
conventions, qualification and migration examples.

Coordinate operations cover ECEF, ENU, NED and explicitly oriented scene-local rigid frames.
Epoch validation is structural, not a leap-second database or historical time equivalence
service. WGS84 constant-height points are reference surfaces, not DEM terrain. PGA remains
host-controlled outside capture; phase mapping/application are explicit separate operations.

See the [processing reading order](README.md) for the implemented surface. Propagation and
autofocus beyond it are planned work, not installed API. The bistatic autofocus domain is not yet qualified.

## Resource and replay limits

The implementation retains MatX storage/expressions and a narrow checked FFT adaptation
for native-error reporting, context identity and workspace/graph lifetime gaps. No public
FFT workspace owner, generic preparation framework or new cache is introduced.

Supported captured chains require completed successful eager warm-up on the same stream,
fixed signatures/addresses and the operation's published capture profile. Graph memory nodes
own captured scratch; graph user objects retain resource generations. Retire executables,
graphs and supported clones, acknowledge asynchronous retirement, then explicitly close
retained owners before teardown. Explicit close reports completion/errors; a failed close
keeps the handle. Destructors hand off retirement without blocking on external graph release.

### SAR replay support

Each row supports weighted and unweighted submissions with the checked positive
injective strides and byte offsets. Fresh calls overwrite the destination.
Retained replay supports add, original-data subtract, snapshot, and reset on
unscrolled or eagerly reset geometry.

| Model and backend | Fresh geometry | Retained geometry | Complex samples / real geometry |
| --- | --- | --- | --- |
| Effective centre, all eight standard MatX presets | Affine or borrowed XYZ | Affine or owner-copied XYZ | 64 / 32 or 64, 128 / 64 |
| Explicit Tx/Rx, direct FP64 | Affine or borrowed XYZ | Affine or owner-copied XYZ | 64 or 128 / 64 |
| Explicit Tx/Rx, anchored Taylor | Affine | Creation affine grid | 64 or 128 / 64 |

Custom `MidpointOptions`, including third-order TaylorFast, use the same
replay profile. Fixed and zero height in midpoint formation require affine metadata or a
validated private point copy. Fresh borrowed points use variable height during
capture. The experimental midpoint routes require eager execution.

Complete eager preparation on the recording stream, including any FFT,
coefficient and owner scratch preparation, before recording. Keep addresses,
layouts, sizes, configuration and sampling fixed for the graph. Signal,
trajectory, reference, supplied taper, weights and fresh XYZ values may change
at those addresses between ordered launches. For anchored Taylor the supplied
leg bound covers all replayed trajectories. Generate tap payloads in caller
storage before capture for window profiles that use a generated-coefficient
cache. Use the supplied-tap compression entry point during capture.

A standalone checked Tx/Rx formation kernel uses no graph-owned scratch.
Kernel-only graphs can be cloned within the CUDA profile. Compression chains
that contain allocation nodes use one executable and require the existing
retirement sequence. While a retained graph holds the owner, a competing graph
and eager owner mutations are refused. The caller can launch on another stream
in the same context with an explicit dependency that preserves serialization.

### Record and replay a retained Tx/Rx image

This C++20 sequence uses installed headers and links with `cuRF::processing`
and `CUDA::cudart`. Supply a valid grid, a recording stream, and device
tensors for complex64 history, profiles and snapshot, float32 taper taps,
and float64 Tx, Rx and references. Supply sampling derived for the selected
FFT length. The callback enqueues in-place input updates on the same stream
before each launch. Keep the tensors, any asynchronous copy sources, and the
CUDA context alive through retirement.

```cpp
#include <cuda_runtime_api.h>

#include <cstdint>
#include <stdexcept>

#include "curf/signal/accumulator.hpp"
#include "curf/signal/sar_processing.hpp"

template <class UpdatePayloads>
void replay_two_leg(
    const curf::coordinates::ImageGrid& grid, const DLTensor& history,
    const DLTensor& taps, const DLTensor& profiles, const DLTensor& tx,
    const DLTensor& rx, const DLTensor& references, const DLTensor& snapshot,
    std::int64_t fft_length, curf_sar_range_profile_sampling sampling,
    cudaStream_t stream, UpdatePayloads update_payloads) {
  namespace sar = curf::signal;
  const auto check = [](cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  };
  sar::BackprojectionAccumulator<float, double> owner(
      grid, {sar::BackprojectionModel::explicit_tx_rx,
             sar::BackprojectionBackend::direct_fp64}, stream);
  const auto add = [&] {
    sar::sar_range_compress<float>(history, taps, profiles, fft_length,
                                   sar::FftNormalization::backward, stream);
    owner.add_pulses(profiles, tx, rx, references, sampling.range_spacing_m,
                     sampling.range_origin_m, sampling.phase_reference_frequency_hz, stream);
  };

  add();
  owner.copy_image(snapshot, stream);
  owner.reset(stream);
  check(cudaStreamSynchronize(stream));

  cudaGraph_t graph{};
  cudaGraphExec_t executable{};
  check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  owner.reset(stream);
  add();
  owner.copy_image(snapshot, stream);
  check(cudaStreamEndCapture(stream, &graph));
  check(cudaGraphInstantiateWithFlags(&executable, graph, 0));

  for (int iteration = 0; iteration < 2; ++iteration) {
    update_payloads(iteration, stream);
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    // Consume or preserve this snapshot before the next launch overwrites it.
  }

  check(cudaStreamSynchronize(stream));
  check(cudaGraphExecDestroy(executable));
  check(cudaGraphDestroy(graph));
  owner.wait_for_graph_retirement();
  owner.close();
}
```

The sequence shows successful submission and teardown. Applications should
also retire graph handles on errors and end or discard a failed recording.
One live graph owns the accumulator's recorded generation. Record snapshot
and reset in that graph, or perform them eagerly after retirement. For a
rolling strip, retire the graph, scroll eagerly, complete preparation, and
record add and snapshot on the resulting grid.

Processing contexts must outlive caches and deferred cleanup. Device reset, ephemeral
context recycling, actual hot unmapping, arbitrary shared-plan concurrency and graph updates
are unsupported. NODELETE retains callback code; successful dlclose/reopen does not promise
hot unload. Scratch-pool release policy is not a live-memory cap or a performance guarantee.

## Recommended eager tensor-to-image path

1. Start with uniformly spaced, negative-phase frequency history on a CUDA device. Apply
   any acquisition and matched-reference corrections required by the data before compression.
   Use backward-normalized `sar_range_compress` and state the window policy explicitly.
2. Derive spacing, bin-zero origin and carrier reference from the same observed frequencies
   and FFT length. Use the full centred profile for midpoint formation. When cropping for
   explicit Tx/Rx, add the number of discarded leading bins times the spacing to the origin.
3. Use one local Cartesian or ECEF frame for geometry, reference points and the affine
   image grid. For a collection with separate antenna positions, assess the midpoint error
   over the grid before deciding whether a single phase centre is adequate.
4. Form a fresh complex image on the caller's stream. Keep the input and output allocations
   alive through stream completion. Optional pulse weights scale the coherent sum.

| Geometry and propagation | Recommended backend | Sample / geometry precision for this qualification |
| --- | --- | --- |
| Midpoint is adequate and the antenna is well separated from each output tile | Effective centre, `block_taylor_fast` | Complex64 / float64 is a practical starting point for local or ECEF geometry |
| Midpoint reference image, very tight phase or image error budget, or geometry outside TaylorFast's useful range | Effective centre, `direct_fp64` | Complex64 or complex128 / float64, local or ECEF |
| Separated legs that must be evaluated independently | Explicit Tx/Rx, `direct_fp64` | Complex64 or complex128 / float64, local or ECEF |
| Explicit Tx/Rx with a conservative lower bound on both leg ranges and admitted tile geometry | Explicit Tx/Rx, `block_taylor_two_leg_fp64` | Complex64 or complex128 / float64. Compare with direct Tx/Rx for the collection |

Start with MatX TaylorFast for midpoint imaging. Check a representative image against
direct FP64 when the standoff, tile footprint, carrier frequency or accuracy requirement
changes materially. The midpoint setup assessment covers the propagation approximation.
TaylorFast's range approximation, sampled phase and float32 accumulation have a separate
error budget. Its compute mode is independent of storage. Float64 position storage remains
recommended for ECEF, and complex128 sample storage alone does not enable double accumulation.

The checks cover compact and positively strided tensors, including skew affine grids and
strided cropped profiles in the Tx/Rx cases. Midpoint with float32 coordinates also passed
the tested small local fixtures. See the [backend guide](backprojection.md) for alternate backends,
explicit-point support and the midpoint restriction for non-centred origins.
The [eager SAR qualification record](validation.md#eager-sar-qualification) gives the
tested fixtures, error budgets and reproduction commands.

## Fixed-grid accumulation

Use one accumulator to add or remove pulse batches on a fixed grid. Select
propagation and backend explicitly. For midpoint workflows with suitable
geometry, use `block_taylor_fast`. The configured C constructor and C++
`BackprojectionAccumulator` constructor accept a `BackprojectionConfig`.
`info()` in C++ and `curf_backprojection_accumulator_get_info` in C
report the creation-bound model, backend and minimum leg range.

For explicit Tx/Rx, choose `direct_fp64` or `block_taylor_two_leg_fp64`
on an affine local Cartesian or ECEF grid. Direct FP64 also accepts explicit XYZ points through `curf_backprojection_accumulator_create_points_configured` or the configured C++ point constructor. Both accept complex64 or
complex128 samples and require float64 Tx, Rx and reference positions. Set
the leg bound to zero for direct FP64. For anchored Taylor, supply a
conservative lower bound at creation that holds for both legs over every
pixel and all submitted pulses. Every update checks that bound against the
batch's carrier and bin spacing.

Use `add_pulses` and `subtract_pulses` in C++, or
`curf_backprojection_accumulator_add` and
`curf_backprojection_accumulator_subtract` in C. Supply separate Tx and Rx
for explicit Tx/Rx. In C pass a null Rx for midpoint. In C++ weighted overloads
take weights after spacing, origin and carrier.
Subtraction uses the original profiles, positions, references, weights and
sampling. Update calls borrow those inputs through stream completion.
For explicit Tx/Rx, the batch sum and retained pixel are combined in double
and rounded to the image type once per batch. Many small batches can
accumulate float32 rounding with `BackprojectionAccumulator<float, double>`.
For multi-batch float64 dynamic range, use
`BackprojectionAccumulator<double, double>`. Empty batches and one-bin
profiles leave the image unchanged. Snapshots,
reset, and close use the same owner and cross-stream ordering as midpoint.
A failed submission after enqueueing may have affected the image. Reset
clears it for reuse. Eager `direct_fp64` Tx/Rx supports replacement between
affine grids and explicit points. Replacement clears the image. A forward
affine row scroll preserves overlapping values at their physical locations,
zeros new rows and blocks subtraction until reset or replacement. Anchored
Tx/Rx uses its creation grid. Both Tx/Rx backends support graph replay on fixed
geometry. After an eager scroll and completed warm-up on the recording stream,
record add and snapshot on the updated grid. Subtraction and captured reset
are refused until an eager reset or replacement restores subtraction eligibility.

## Native CPHD profile

The [native CPHD format profile](cphd.md) covers the supported reader and writer
combinations and their evidence. CPHD 1.1.0 support includes uncompressed CF8/CI4/CI2 signal in FX/TOA
domains, structured metadata, native PVP fields and support arrays. Host/device decoding,
staging requirements, native SAR metadata extraction, explicit authoring and finalization
remain format-specific operations. File publication follows the writer's completion checks;
raw simulator directory files keep their separate lifecycle and meaning.

SICD/NITF and HDF5 qualification, universal schema/vendor conformance, DEM integration,
broader platform qualification and binary SDK archives are outside the
[bounded SAR source profile](source-release.md). Optional SICD has its own
implemented interface and qualification; it is disabled in this source profile.
The [native CPHD examples](../../examples/synthetic-aperture-radar/image_formation/README.md) cover standalone formation and midpoint autofocus.
Downloaded collections, generated images, raw logs and benchmark outputs stay out of Git.

## Qualification status

[Processing validation](validation.md) distinguishes destination checks
from inherited evidence. Source closeout counts are not destination qualification. Independent
numerical/CPHD references, both original and imported SAR paths, simulator-disabled tests,
installed/relocated consumers and bounded resource/capture checks remain acceptance gates.
The validation guide gives the measured workload and platform coverage.
