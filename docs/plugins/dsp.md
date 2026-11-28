# dsp

## Purpose

These algorithms are **preliminary simulator-origin implementations intended for
internal simulator use**. The private headers, in-tree targets and callable examples below
describe simulator integration; they do not approve these
implementations as the official public DSP API. Reusing the official window generator
or compact planner does not promote the enclosing algorithm. The
[checked processing guides](../processing/README.md) describe the official public
profile where implemented.

`dsp` is a shared library, not a plug-in. It holds the signal-processing
simulator adapters for CA-CFAR, the FMCW range and Doppler FFTs, and PD pulse
compression and range-Doppler. Each algorithm works
on caller-provided tensors, for in-tree simulator and regression callers. It registers no stage or model.

The runtime library is `<install-prefix>/lib/libcurf_dsp.so`; its headers and
`cuRF::dsp` target are private to the source build. Sources and private headers
live under capability owners in `src/signal/`. Runtime symbols support the shipped
plug-ins without exporting a public DSP component.

## What it registers

None. The CFAR, FMCW FFT and pulse-compression plug-ins use these adapters.
Clustering, MTI and receive [beamforming](dsp_beamforming.md) call checked processing.

## Inputs and outputs

None: there are no ports. The API is host C++ in namespace `curf::dsp`. Every
fallible call returns `Status` and is `noexcept`. The caller allocates every tensor
(`Tensor::allocate` from a `MemoryPool`, see [core-api.md](../core-api.md)) and
supplies an owning, nondefault `Stream`; the GPU algorithms enqueue work on that
stream without a host wait unless stated.

### Private C++ interfaces (preliminary)

| Header | Declarations | Behavior |
| --- | --- | --- |
| `cfar_internal.hpp` | `CfarOptions`, `cfar_detail` stage adapter | Prepares a training-count-indexed f64 coefficient table when it is smaller than the configured plane and runs the shared CA training ring over dense `[batch, Doppler, range]` maps. It writes component-width power, the training-cell power sum and the thresholded ratio. See [dsp_cfar](dsp_cfar.md). |
| `fmcw_fft.hpp` | `FmcwFftConfig`, `FmcwFftView`, `describe_fmcw_fft`, `FmcwFft` | Windowed C2C range or Doppler transform with orthonormal scaling and Doppler fftshift. See [dsp_fmcw_fft](dsp_fmcw_fft.md). |
| `pc_rd.hpp` | `PcConfig`, `RdConfig`, `describe_pc`, `describe_rd`, `PulseCompression`, `RangeDoppler`, `PcRdRetirement` | FFT matched filtering of `c64` `[channel, pulse, sample]` against a supplied transmit reference with an optional taper, and the windowed pulse-axis FFT of `[batch, pulse, range]`. Physical axes and receiver calibration stay with the stages. The algorithms are on [dsp_pc_rd](dsp_pc_rd.md). |
| `detail/curf_internal/dsp_export.hpp` | `CURF_DSP_EXPORT` | Symbol visibility of the library's exported declarations. |

Each header documents the dtypes, shapes, storage and refusals of its calls.

### Checked C interfaces used by simulator stages

| Header | Declarations | Behavior |
| --- | --- | --- |
| `grouping.h` | Checked GPU DBSCAN and grouped reductions | Shared clustering for the SDK and simulator. See [dsp_cluster](dsp_cluster.md). |
| `conditioning.h` | Checked length-preserving double delay | Three-pulse canceller $[1,-2,1]$ along the pulse axis of an `f32`, `f64`, `c64` or `c128` `[channel, pulse, range]` array, with one-sided first differences at the ends. The algorithm is on [dsp_mti](dsp_mti.md). |

## Parameters

None.

## How to enable

In-tree callers link `cuRF::dsp` privately. External plug-ins use supported stage,
contract and runtime APIs, as demonstrated by [custom CFAR](../../examples/plugins/custom-cfar/README.md).
The private algorithm headers are available in source builds. For a working CA-CFAR
example, see [the oversized-window regression](../../tests/cfar/swapped_window.cpp).
It supplies a device map and three disjoint output maps, prepares the coefficient table with
`cfar_detail::prepare_stage`, checks map descriptors and stream admission, and submits
the shared detector with `cfar_detail::run`.

## Cost and memory

Inputs, outputs and scratch tensors come from the caller. The `describe_*` and
checked DBSCAN requirements functions and the `plan` methods report the shapes and
storage a configuration needs before the caller allocates them.

## Limits

- The GPU algorithms need CUDA storage on one device, an owning nondefault
  stream on that device. CA-CFAR uses 32-bit indexing. PC/RD bounds the FFT
  length and batch to cuFFT's signed-int limits. PC/RD and FMCW use 64-bit
  tensor indexing, with both subject to those cuFFT axis limits.
  Stream capture is unsupported.
- The limits of each algorithm are on its plug-in page (linked in the table
  above).
- The library's soname is `libcurf_dsp.so.1`.

## Tests

The tests below call the library directly. The tests on the six plug-in pages
reach it through the stages.

| Test | Functions exercised |
| --- | --- |
| `cfar.swapped_window` | `cfar_detail::prepare_stage` and `cfar_detail::run` with a training window larger than the map and one +Inf cell: noise map against the host sum. |
| `cpi_windows.weights` | The window and taper weights of `PulseCompression` and `RangeDoppler` for every family, against SciPy FP64 values. |
