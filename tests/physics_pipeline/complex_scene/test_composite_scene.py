# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The end-to-end example: point reflectors plus a boat mesh in one scene.

One scene, two carrier sources: the canonical point scatter stage holds three bright
point reflectors and feeds synthesize.carrier, and a second scatter stage, bound to a
curf.complex_scene mechanism, holds the tug (16,000 faces, all PEC) and feeds
synthesize.carrier_1. The scale
collection images it in FD and in TD with method po; the setup check builds the sbr
(max_bounces 2) configs too, but only po runs here. Each composite runs beside a points-only
and a mesh-only run of the same scene, so:
- each reflector meets the PO mesh checks inside the composite (peak on its pixel, radar
  equation within 0.2 dB), with the boat's measured leakage into its window bounded;
- the composite image and signal are the sum of the two single-source runs (synthesis
  and imaging are linear);
- the boat's image energy lies in its footprint and its brightest-1 % mean agrees
  between FD and TD within the bound set by model scenes under both range responses.
The boat is the tug of examples/maritime/assets/boat.
"""

import functools
import math
from dataclasses import dataclass

import numpy as np
import pytest
import test_sar  # target placement, grid and readers of the SAR checks
import yaml
from complex_scene_composite import (
    COMPLEX_STAGE,
    COMPOSITE_CONFIGS,
    COMPOSITE_METHODS,
    COMPOSITE_MODES,
    REFLECTOR_FOOTPRINT_GAP_CELLS,
    REFLECTOR_RCS_M2,
    REFLECTOR_WINDOW_PX,
    REFLECTORS_M,
    build_composite_config,
    build_points_config,
    composite_bind_motion,
    composite_budgets,
    composite_collection_config,
    composite_mesh_columns,
    composite_mesh_params,
    composite_solver_params,
    reflector_targets,
    require_boat,
)
from complex_scene_scale import (
    ENERGY_FRACTION_MINIMUM,
    SCALE_FIRST_HZ,
    SCALE_GRID_SHAPE,
    SCALE_MAX_TILE_M,
    SCALE_PIXEL_M,
    SCALE_PULSES,
    SCALE_SPEED_MPS,
    SCALE_STEP_HZ,
    SCALE_TX_PER_BLOCK,
    SRP_M,
    TOA_HALF_RANGE_M,
    WRITER_FILE_LIMIT_BYTES,
    MeasuredRun,
    ScaleCase,
    describe,
    energy_fraction_inside,
    footprint_box_m,
    run_measured,
    run_signal,
    scale_grid_axes_m,
    scale_models,
    scale_platform_positions_m,
    scale_resolution_m,
    scale_unambiguous_m,
    set_budgets,
)
from complex_scene_variants import (
    MECHANISM_MODEL,
    MESH_MODEL,
    PEAK_DB_TOLERANCE,
    ROOT,
    SCATTER,
    C,
    _ConfigDumper,
    _ConfigLoader,
    apply_overrides,
    build_variant,
    decibels,
    mechanism_type,
    numeric_strings,
    parabolic_offset,
    point_scene_model,
    set_solver,
    work_limit_overrides,
    write_config,
)
from radar_physics import received_amplitude_sqrt_w

# The PO mesh checks' tolerance, applied to each reflector inside the composite scene.
REFLECTOR_PEAK_DB_TOLERANCE = PEAK_DB_TOLERANCE

# Leakage budgets inside the 0.2 dB tolerance.
MUTUAL_LEAKAGE_MAX_DB = 0.13  # a priori: the other reflectors' sidelobe envelopes
SHIP_LEAKAGE_MAX_DB = 0.03  # measured: max |mesh-only image| in the window
RANGE_ENVELOPE_HALF_WIDTH_M = 3.0  # sidelobe envelope: max of |K| within +-3 m (half a lobe)
KERNEL_STEP_M = 0.05
LFM_SAMPLE_HZ = 4.0e9  # numeric FD pulse spectrum: 20 samples per cycle of the 200 MHz sweep

# Superposition: max |composite - (points + mesh)| / max |composite|, image and signal.
SUPERPOSITION_RTOL = 1e-3
# The mesh-only part must exceed the tolerance tenfold, or the check could not see it.
SUPERPOSITION_DETECTABLE = 10 * SUPERPOSITION_RTOL

FOOTPRINT_KEEP_MINIMUM = 0.85  # a corner scatterer's energy kept by the +-1 cell margin, per mode
TOP_FRACTION = 0.01  # the brightest 1 % of the image's pixels
# FD/TD brightest-1 % mean: the tolerance is the largest
# |TD - FD| over three model families on the example's grid (fd_td_mean_families_db) plus a
# margin for the lattice sampling of the families, the separable model and the TD gain.
FD_TD_MEAN_MARGIN_DB = 0.3
FAMILY_POSITION_STEP_M = 0.25  # isolated point: lattice over the footprint (0, 1/4, 1/2 pixel)
FAMILY_LENGTH_STEP_M = 0.5  # range-extended coherent scatterer: lengths up to the footprint
FAMILY_ELEMENT_M = 0.1  # its in-phase points along range (a fiftieth of the range width)
FAMILY_OFFSETS_PX = ((0.0, 0.0), (0.0, 0.25), (0.0, 0.5), (0.5, 0.0), (0.5, 0.25), (0.5, 0.5))
FAMILY_PAIR_AMPLITUDES = (1.0, 0.5)  # the second point of a pair, in phase or in antiphase
# A factor-2 amplitude error in one mode (a wrong mode normalization; a dropped polarization
# term of equal size) must leave the band from any point-like value, either sign.
MODE_ERROR_DETECTABLE_DB = 20 * math.log10(2.0)


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


def composite_boat_case(method: str) -> ScaleCase:
    """The boat at the SRP, bow toward the radar, as a scale case (footprint and geometry)."""
    return ScaleCase(f"example-boat-{method}", "boat", method)


def build_mesh_config(mode: str, method: str) -> dict:
    """The boat alone: the point scatter stage replaced by the complex stage (as in the scale runs).

    The writer records the mesh carriers.
    """
    config = composite_collection_config(mode)
    variant = build_variant(config, [])
    epoch_gps_ns = variant["models"][MESH_MODEL]["params"]["epoch_gps_ns"]
    variant["models"][MESH_MODEL]["params"] = composite_mesh_params(epoch_gps_ns)
    composite_bind_motion(variant)
    set_solver(variant, composite_solver_params(method))
    columns = composite_mesh_columns(method)
    apply_overrides(variant, work_limit_overrides(config, columns))
    set_budgets(variant, composite_budgets(method, columns))
    return variant


@dataclass(frozen=True)
class CompositeRun:
    """One example run: mode, scene (composite, points or mesh) and method (None for points)."""

    mode: str
    scene: str
    method: str | None = None

    @property
    def name(self) -> str:
        """example-<mode>-<scene>[-<method>]: the config and run name."""
        return "-".join(part for part in ("example", self.mode, self.scene, self.method) if part)

    def config(self) -> dict:
        """The run's config."""
        if self.scene == "points":
            return build_points_config(self.mode)
        if self.scene == "mesh":
            return build_mesh_config(self.mode, self.method)
        return build_composite_config(self.mode, self.method)


# The methods run here. The SBR boat is run by test_mesh_scale.py (tiling, budgets, TOA) and,
# through the sbr example configs (still generated and checked by setup), by
# simulator.meshes.example_boat.
RUN_METHODS = ("po",)

COMPOSITE_RUNS = [
    CompositeRun(mode, scene, method)
    for mode in COMPOSITE_MODES
    for scene, method in [("points", None)]
    + [(scene, method) for method in RUN_METHODS for scene in ("mesh", "composite")]
]


@pytest.fixture(scope="module")
def composite_runs():
    """Example runs by (mode, scene, method), each run once per module through run_measured.

    run_measured records the wall time per block, the memory plan and peak device memory in
    <run>/measurements.json. A failed run is remembered.
    """
    cache: dict[str, object] = {}

    def get(mode: str, scene: str, method: str | None = None) -> MeasuredRun:
        require_boat()
        case = CompositeRun(mode, scene, None if scene == "points" else method)
        if case.name not in cache:
            config = write_config(case.config(), case.name, COMPOSITE_CONFIGS[mode])
            measured = run_measured(config, case.name)
            print(describe(measured))
            if measured.code != 0:
                tail = (measured.run.directory / "stderr.log").read_text()[-2000:]
                cache[case.name] = AssertionError(
                    f"curf-run exited {measured.code} for {case.name}:\n{tail}"
                )
            else:
                cache[case.name] = measured
        result = cache[case.name]
        if isinstance(result, BaseException):
            pytest.fail(str(result), pytrace=False)
        return result

    return get


# ---------------------------------------------------------------------------
# Closed forms: radar equation, TD sampling gain, range and cross-range responses
# ---------------------------------------------------------------------------


def lfm_pulse(t_s: np.ndarray, duration_s: float, bandwidth_hz: float) -> np.ndarray:
    """Baseband LFM exp(i 2 pi (k t^2 / 2 - B t / 2)) on [0, T) (test_sar's pulse)."""
    inside = (t_s >= 0) & (t_s < duration_s)
    cycles = 0.5 * (bandwidth_hz / duration_s) * t_s * t_s - 0.5 * bandwidth_hz * t_s
    return np.where(inside, np.exp(2j * np.pi * cycles), 0)


def td_sampling_gains(ranges_m: np.ndarray) -> np.ndarray:
    """Complex TD gain per pulse for echoes at these monostatic ranges (test_sar's finite law).

    test_sar.td_sampling_gain evaluates it for its own target; this is the same arithmetic
    for any range: echo y[n] = s(t0 + n dt - 2R/c), matched against s(m dt) with the
    refocus exp(+i 2 pi nu 2R/c), normalized by sum |W|^2.
    """
    models = test_sar.load_models(test_sar.TD)
    timing, waveform = models["timing"]["params"], models["waveform"]["params"]
    reference_params = models["reference"]["params"]
    duration_s, bandwidth_hz = waveform["duration"], waveform["bandwidth"]
    dt, t0 = timing["axis_step"], timing["axis0"]
    samples = lfm_pulse(np.arange(round(duration_s / dt)) * dt, duration_s, bandwidth_hz)
    reference = test_sar.zoh_spectrum(samples, 0.0, models)
    nu = (reference_params["first_bin"] + np.arange(reference_params["frequency_count"])) / (
        reference_params["fft_length"] * dt
    )
    gains = []
    for delay_s in 2 * np.asarray(ranges_m, dtype=float) / C:
        times_s = t0 + np.arange(timing["sample_count"]) * dt - delay_s
        echo = lfm_pulse(times_s, duration_s, bandwidth_hz)
        spectrum = test_sar.zoh_spectrum(echo, t0, models)
        matched = np.sum(np.conj(reference) * spectrum * np.exp(2j * np.pi * nu * delay_s))
        gains.append(matched / np.sum(np.abs(reference) ** 2))
    return np.array(gains)


def expected_point_peak_sqrt_w(mode: str, position_m, rcs_m2: float) -> float:
    """Image value at a point's own pixel: the radar-equation peak in the scale collection.

    FD: mean over pulses of the received amplitude (test_sar.expected_peak_sqrt_w).
    TD: |mean_p A_p g_p|, g_p the TD sampling gain of pulse p.
    """
    models = test_sar.load_models(COMPOSITE_CONFIGS[mode])
    timing = models["timing"]["params"]
    ranges_m = np.linalg.norm(np.asarray(position_m, float) - scale_platform_positions_m(), axis=1)
    amplitude = received_amplitude_sqrt_w(
        timing["peak_power_w"],
        models["tx_pattern"]["params"]["power_gain"],
        models["rx_pattern"]["params"]["power_gain"],
        rcs_m2,
        C / timing["carrier_hz"],
        ranges_m,
        ranges_m,
        timing["tx_loss"],
    )
    if mode == "fd":
        return float(np.mean(amplitude))
    return float(abs(np.mean(amplitude * td_sampling_gains(ranges_m))))


def reflector_peak_sqrt_w(mode: str, index: int) -> float:
    """The expected image peak of reflector `index` (radar equation)."""
    return expected_point_peak_sqrt_w(mode, REFLECTORS_M[index], REFLECTOR_RCS_M2[index])


def unit_point_peak_sqrt_w(mode: str) -> float:
    """The image peak of a 1 m^2 point at the SRP: the dBsm-equivalent reference."""
    return expected_point_peak_sqrt_w(mode, SRP_M, 1.0)


@functools.cache
def range_weights(mode: str) -> tuple[np.ndarray, np.ndarray]:
    """(baseband frequency of each range sample [K] in Hz, its image weight |w_k|^2).

    FD: the 33 stepped frequencies, weighted by the continuous LFM spectrum (2 us, 200 MHz)
    evaluated numerically. TD: the 65 matched bins, weighted by the ZOH spectrum of the
    sampled 0.8 us, 20 MHz pulse (sar_reference.hpp, test_sar.zoh_spectrum).
    """
    if mode == "fd":
        models = scale_models()
        timing, waveform = models["timing"]["params"], models["waveform"]["params"]
        offsets_hz = (
            SCALE_FIRST_HZ
            + SCALE_STEP_HZ * np.arange(timing["sample_count"])
            - timing["carrier_hz"]
        )
        t_s = np.arange(0.0, waveform["duration"], 1 / LFM_SAMPLE_HZ)
        pulse = lfm_pulse(t_s, waveform["duration"], waveform["bandwidth"])
        spectrum = np.exp(-2j * np.pi * np.outer(offsets_hz, t_s)) @ pulse / LFM_SAMPLE_HZ
        return offsets_hz, np.abs(spectrum) ** 2
    models = test_sar.load_models(test_sar.TD)
    timing, waveform = models["timing"]["params"], models["waveform"]["params"]
    reference = models["reference"]["params"]
    dt = timing["axis_step"]
    duration_s, bandwidth_hz = waveform["duration"], waveform["bandwidth"]
    samples = lfm_pulse(np.arange(round(duration_s / dt)) * dt, duration_s, bandwidth_hz)
    bins = reference["first_bin"] + np.arange(reference["frequency_count"])
    weights = np.abs(test_sar.zoh_spectrum(samples, 0.0, models)) ** 2
    return bins / (reference["fft_length"] * dt), weights


def range_kernel(mode: str, offsets_m) -> np.ndarray:
    """|K(dR)|: the normalized range response at a one-way range offset dR (peak 1 at 0).

    K(dR) = sum_k |w_k|^2 exp(-i 4 pi f_k dR / c) / sum_k |w_k|^2; the carrier factor has
    unit magnitude, so baseband frequencies give the same |K|.
    """
    frequencies_hz, weights = range_weights(mode)
    offsets_m = np.atleast_1d(np.asarray(offsets_m, dtype=float))
    phases = np.exp(-4j * np.pi * np.outer(offsets_m, frequencies_hz) / C)
    return np.abs(phases @ weights) / weights.sum()


def range_profile(mode: str, sources_y_m, amplitudes) -> np.ndarray:
    """sum_j a_j K(y_j - y) at every grid row y: the complex range image of one column's sources.

    K is the complex baseband response above (K(0) = 1), so in-phase a_j are coherent in the
    focused image. Range is measured along y (broadside: the range curvature within +-3 m
    of the column is 5 mm). Factored per frequency, about the SRP for conditioning.
    """
    frequencies_hz, weights = range_weights(mode)
    _, y_m = scale_grid_axes_m()
    phase = 4j * np.pi / C
    sources_y_m = np.atleast_1d(np.asarray(sources_y_m, dtype=float)) - SRP_M[1]
    spectrum = np.exp(-phase * np.outer(frequencies_hz, sources_y_m)) @ np.atleast_1d(amplitudes)
    rows = np.exp(phase * np.outer(y_m - SRP_M[1], frequencies_hz))
    return rows @ (weights * spectrum) / weights.sum()


def range_envelope(mode: str, offset_m: float) -> float:
    """Sidelobe envelope: the largest |K| within RANGE_ENVELOPE_HALF_WIDTH_M of the offset.

    Half a sidelobe width either side covers the position errors of the separable model
    (range curvature over the aperture, the frequency-dependent cross-range phase).
    """
    half = RANGE_ENVELOPE_HALF_WIDTH_M
    offsets_m = offset_m + np.arange(-half, half + KERNEL_STEP_M / 2, KERNEL_STEP_M)
    return float(range_kernel(mode, offsets_m).max())


@functools.cache
def range_resolution_by_mode_m(mode: str) -> float:
    """Full -3 dB width of |K| (FD: about 5.0 m; TD: about 7.0 m)."""
    low, high = 0.0, 1.0
    while range_kernel(mode, high)[0] ** 2 > 0.5:
        high *= 1.5
    for _ in range(60):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if range_kernel(mode, middle)[0] ** 2 > 0.5 else (low, middle)
    return 2 * low


def range_period_m(mode: str) -> float:
    """The range response's period, c / (2 df): the unambiguous range (FD 187.4 m, TD 383.7 m)."""
    frequencies_hz, _ = range_weights(mode)
    return C / (2 * (frequencies_hz[1] - frequencies_hz[0]))


def aperture_center_m() -> np.ndarray:
    """Mean phase-center position over the 8 pulses."""
    return np.mean(scale_platform_positions_m(), axis=0)


def cross_range_cycles(source_m, pixel_m) -> float:
    """Cross-range phase step per pulse (cycles) between a source and another pixel.

    The two-way phase of pulse p changes by 2 d u / lambda per pulse, u the direction
    cosine along the track; s = (2 d / lambda) (u_source - u_pixel).
    """
    timing = scale_models()["timing"]["params"]
    spacing_m = SCALE_SPEED_MPS / timing["timing"]["prf_hz"]
    center = aperture_center_m()

    def direction_cosine(point_m) -> float:
        offset = np.asarray(point_m, dtype=float) - center
        return float(offset[0] / np.linalg.norm(offset))

    wavelength_m = C / timing["carrier_hz"]
    return 2 * spacing_m / wavelength_m * (direction_cosine(source_m) - direction_cosine(pixel_m))


def cross_range_envelope(cycles: float) -> float:
    """Sidelobe envelope of the 8-pulse rectangular Dirichlet response: min(1, 1/(P |sin pi s|))."""
    denominator = SCALE_PULSES * abs(math.sin(math.pi * cycles))
    return 1.0 if denominator <= 1.0 else 1.0 / denominator


def sidelobe_envelope(mode: str, source_m, pixel_m) -> float:
    """Bound on |image of a unit-peak point at source_m| at pixel_m (separable envelopes)."""
    center = aperture_center_m()
    offset_m = np.linalg.norm(np.asarray(source_m) - center) - np.linalg.norm(
        np.asarray(pixel_m) - center
    )
    cycles = cross_range_cycles(source_m, pixel_m)
    return range_envelope(mode, offset_m) * cross_range_envelope(cycles)


def mutual_leakage_bound(mode: str, index: int) -> float:
    """sum_j (peak_j / peak_i) * envelope(j -> i) over the other reflectors: |dI_i| / peak_i."""
    own = reflector_peak_sqrt_w(mode, index)
    total = 0.0
    for other, position_m in enumerate(REFLECTORS_M):
        if other != index:
            peak = reflector_peak_sqrt_w(mode, other)
            total += peak / own * sidelobe_envelope(mode, position_m, REFLECTORS_M[index])
    return total


def kept_energy_fraction(mode: str) -> float:
    """Energy of a point kept within one -3 dB width past it, outward, on both axes.

    One-sided tails over one period of each response: range |K|^2 (this mode), cross range
    the 8-pulse Dirichlet^2, with the scale collection's cross-range width.
    """
    width_m = range_resolution_by_mode_m(mode)
    half_m = range_period_m(mode) / 2
    offsets_m = np.arange(-half_m, half_m, KERNEL_STEP_M)
    power = range_kernel(mode, offsets_m) ** 2
    range_tail = float(power[offsets_m > width_m].sum() / power.sum())

    _, cross_width_m = scale_resolution_m()
    _, cross_period_m = scale_unambiguous_m()
    cycles = np.arange(-0.5, 0.5, 1e-5)
    dirichlet = np.ones_like(cycles)
    nonzero = np.abs(np.sin(np.pi * cycles)) > 1e-12
    dirichlet[nonzero] = (
        np.sin(SCALE_PULSES * np.pi * cycles[nonzero])
        / (SCALE_PULSES * np.sin(np.pi * cycles[nonzero]))
    ) ** 2
    cross_tail = float(dirichlet[cycles > cross_width_m / cross_period_m].sum() / dirichlet.sum())
    return (1 - range_tail) * (1 - cross_tail)


@functools.cache
def cross_range_geometry() -> tuple[float, np.ndarray]:
    """(2 d / lambda, aperture center): the constants of cross_range_cycles, loaded once."""
    timing = scale_models()["timing"]["params"]
    spacing_m = SCALE_SPEED_MPS / timing["timing"]["prf_hz"]
    return 2 * spacing_m / (C / timing["carrier_hz"]), aperture_center_m()


def cross_range_response(source_x_m: float, source_y_m: float) -> np.ndarray:
    """The real 8-pulse Dirichlet sin(P pi s) / (P sin pi s) at every grid column (source's row).

    s is cross_range_cycles(source, (x, source_y, 0)) for all columns at once; the response
    is identical in FD and TD.
    """
    scale, center = cross_range_geometry()
    x_m, _ = scale_grid_axes_m()

    def direction_cosine(x):
        return (x - center[0]) / np.hypot(x - center[0], source_y_m - center[1])

    cycles = scale * (direction_cosine(source_x_m) - direction_cosine(x_m))
    denominator = SCALE_PULSES * np.sin(np.pi * cycles)
    response = np.ones_like(cycles)
    nonzero = np.abs(denominator) > 1e-12
    response[nonzero] = np.sin(SCALE_PULSES * np.pi * cycles[nonzero]) / denominator[nonzero]
    return response


def top_db(magnitude: np.ndarray, reference: float = 1.0) -> np.ndarray:
    """20 log10 of the brightest TOP_FRACTION of the values over the reference, brightest first."""
    values = np.sort(np.ravel(magnitude))[::-1]
    count = max(1, int(round(TOP_FRACTION * values.size)))
    return 20 * np.log10(values[:count] / reference)


def model_mean_difference_db(columns) -> float:
    """TD - FD brightest-1 % mean (dB) of a separable model image on the example's grid.

    columns: (x, ys, amplitudes) per cross-range position; its image is
    D(x -> column) * sum_j a_j K(y_j - row), with D taken at the mean y. Each mode is
    referenced to its own unit point, as the dBsm-equivalent reference does.
    """
    means = {}
    for mode in COMPOSITE_MODES:
        image = sum(
            np.outer(range_profile(mode, ys, amplitudes), cross_range_response(x, np.mean(ys)))
            for x, ys, amplitudes in columns
        )
        means[mode] = float(np.mean(top_db(np.abs(image))))
    return means["td"] - means["fd"]


@functools.cache
def fd_td_mean_families_db() -> dict:
    """(min, max) of the TD - FD brightest-1 % mean per model family, over the boat's footprint.

    The footprint is the union of both methods' boxes (sbr: 3.2 x 17.3 m). Cross range is
    identical in both modes; the families differ in how the range responses combine:
    - point: one isolated point on a FAMILY_POSITION_STEP_M lattice over the footprint
      (sub-pixel offsets 0, 1/4 and 1/2 on both axes);
    - line: a range-extended coherent scatterer (in-phase points every FAMILY_ELEMENT_M) of
      every length up to the footprint's range extent, centered on the SRP at the
      FAMILY_OFFSETS_PX (cross range, range) sub-pixel offsets;
    - pair: a unit point at the SRP and a second point (FAMILY_PAIR_AMPLITUDES, in phase
      or in antiphase) up to the range extent behind it, in its column or a footprint
      width across: unresolved interference that the two responses weight differently.
    """
    boxes = np.array([footprint_box_m(composite_boat_case(method)) for method in COMPOSITE_METHODS])
    low, high = boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)
    step = FAMILY_POSITION_STEP_M
    xs = np.arange(math.floor(low[0] / step), math.ceil(high[0] / step) + 1) * step
    ys = np.arange(math.floor(low[1] / step), math.ceil(high[1] / step) + 1) * step
    points = [model_mean_difference_db([(x, [y], [1.0])]) for x in xs for y in ys]

    extent_m = float(high[1] - low[1])
    lines = []
    for length_m in np.arange(FAMILY_LENGTH_STEP_M, extent_m + 1e-9, FAMILY_LENGTH_STEP_M):
        count = int(round(length_m / FAMILY_ELEMENT_M)) + 1
        along_m = np.linspace(-length_m / 2, length_m / 2, count)
        for dx_px, dy_px in FAMILY_OFFSETS_PX:
            line_y_m = SRP_M[1] + dy_px * SCALE_PIXEL_M + along_m
            columns = [(dx_px * SCALE_PIXEL_M, line_y_m, np.full(count, 1.0 / count))]
            lines.append(model_mean_difference_db(columns))

    pairs = []
    width_m = float(high[0] - low[0])
    for apart_m in np.arange(FAMILY_LENGTH_STEP_M, extent_m + 1e-9, FAMILY_LENGTH_STEP_M):
        for across_m in (0.0, width_m):
            for amplitude in FAMILY_PAIR_AMPLITUDES:
                for sign in (1.0, -1.0):
                    columns = [
                        (0.0, [SRP_M[1]], [1.0]),
                        (across_m, [SRP_M[1] + apart_m], [sign * amplitude]),
                    ]
                    pairs.append(model_mean_difference_db(columns))
    return {
        "point": (min(points), max(points)),
        "line": (min(lines), max(lines)),
        "pair": (min(pairs), max(pairs)),
        "extent_m": extent_m,
    }


def fd_td_mean_tolerance_db() -> float:
    """|TD - FD| bound on the brightest-1 % mean (dBsm-equivalent) of the same mesh-only scene.

    The largest |TD - FD| over the model families, plus FD_TD_MEAN_MARGIN_DB.
    """
    families = fd_td_mean_families_db()
    extremes = [abs(value) for key in ("point", "line", "pair") for value in families[key]]
    return max(extremes) + FD_TD_MEAN_MARGIN_DB


# ---------------------------------------------------------------------------
# Image readers
# ---------------------------------------------------------------------------


def predicted_pixel(picture, position_m) -> tuple[int, int]:
    """(iy, ix) of the pixel whose scene position is the point (reflectors sit on centers)."""
    distance = np.linalg.norm(picture.scene_m[..., :2] - np.asarray(position_m)[:2], axis=2)
    iy, ix = np.unravel_index(int(distance.argmin()), distance.shape)
    assert distance[iy, ix] < 1e-6, (position_m, picture.scene_m[iy, ix])
    return int(iy), int(ix)


def window(values: np.ndarray, pixel: tuple[int, int]) -> np.ndarray:
    """The (2w + 1)^2 window centered on a pixel."""
    w = REFLECTOR_WINDOW_PX
    iy, ix = pixel
    return values[iy - w : iy + w + 1, ix - w : ix + w + 1]


def top_statistics_db(picture, reference_sqrt_w: float) -> dict:
    """Brightest-1 % statistics in dB relative to a 1 m^2 point at the SRP (dBsm-equivalent)."""
    values_db = top_db(picture.magnitude, reference_sqrt_w)
    iy, ix = picture.peak()
    return {
        "pixels": int(values_db.size),
        "mean_db": float(np.mean(values_db)),
        "threshold_db": float(values_db[-1]),
        "peak_db": float(values_db[0]),
        "peak_xy_m": [float(v) for v in picture.scene_m[iy, ix, :2]],
    }


# ---------------------------------------------------------------------------
# Setup (host only; runs nothing)
# ---------------------------------------------------------------------------


def test_composite_case_setup():
    """Guards the example case: placement, collection, leakage bounds and the configs."""
    require_boat()
    x_m, y_m = scale_grid_axes_m()
    w = REFLECTOR_WINDOW_PX
    unambiguous_range_m, unambiguous_cross_m = scale_unambiguous_m()
    assert x_m[-1] - x_m[0] < unambiguous_cross_m
    for mode in COMPOSITE_MODES:
        assert y_m[-1] - y_m[0] < range_period_m(mode), mode
    assert range_period_m("fd") == pytest.approx(unambiguous_range_m, rel=1e-9)

    # Tiles at most a quarter of the finest resolution in either mode.
    _, cross_range_m = scale_resolution_m()
    resolutions = {mode: range_resolution_by_mode_m(mode) for mode in COMPOSITE_MODES}
    finest_m = min(cross_range_m, *resolutions.values())
    assert finest_m / 4 >= SCALE_MAX_TILE_M, resolutions

    # The footprint +- one resolution cell lies inside the grid; a corner scatterer keeps
    # enough energy inside that margin for the >= 0.8 check.
    for method in COMPOSITE_METHODS:
        box = footprint_box_m(composite_boat_case(method))
        for mode in COMPOSITE_MODES:
            margin = (cross_range_m, resolutions[mode])
            assert box[0, 0] - margin[0] >= x_m[0] and box[1, 0] + margin[0] <= x_m[-1], box
            assert box[0, 1] - margin[1] >= y_m[0] and box[1, 1] + margin[1] <= y_m[-1], box
        print(f"boat {method}: footprint {np.round(box, 2).tolist()} m")
    for mode in COMPOSITE_MODES:
        kept = kept_energy_fraction(mode)
        print(f"{mode}: range width {resolutions[mode]:.3f} m, corner energy kept {kept:.4f}")
        assert kept >= FOOTPRINT_KEEP_MINIMUM, (mode, kept)

    # Reflectors: on pixel centers, windows inside the grid, clear of the boat in range.
    sbr_box = footprint_box_m(composite_boat_case("sbr"))
    gap_m = REFLECTOR_FOOTPRINT_GAP_CELLS * max(resolutions.values())
    for position_m in REFLECTORS_M:
        ix, iy = np.flatnonzero(x_m == position_m[0]), np.flatnonzero(y_m == position_m[1])
        assert len(ix) == 1 and len(iy) == 1, f"{position_m} is not on a pixel center"
        assert w <= ix[0] < len(x_m) - w and w <= iy[0] < len(y_m) - w, position_m
        assert position_m[1] <= sbr_box[0, 1] - gap_m or position_m[1] >= sbr_box[1, 1] + gap_m

    # Delays: the FD TOA support (+-1 us) and the TD sampling window hold every echo whole.
    radar_m = scale_platform_positions_m()
    srp_range_m = np.linalg.norm(radar_m - SRP_M, axis=1)
    td_timing = test_sar.load_models(test_sar.TD)["timing"]["params"]
    td_duration_s = test_sar.load_models(test_sar.TD)["waveform"]["params"]["duration"]
    window_end_s = td_timing["axis0"] + td_timing["sample_count"] * td_timing["axis_step"]
    extremes_m = [*REFLECTORS_M]
    for method in COMPOSITE_METHODS:
        box = footprint_box_m(composite_boat_case(method))
        extremes_m += [(box[i, 0], box[j, 1], 0.0) for i in (0, 1) for j in (0, 1)]
    for point_m in extremes_m:
        ranges_m = np.linalg.norm(np.asarray(point_m) - radar_m, axis=1)
        assert np.all(np.abs(ranges_m - srp_range_m) < TOA_HALF_RANGE_M), point_m
        delays_s = 2 * ranges_m / C
        assert np.all(delays_s >= td_timing["axis0"]), point_m
        assert np.all(delays_s + td_duration_s <= window_end_s), point_m

    # A priori leakage between reflectors (sidelobe envelopes), within its budget.
    for mode in COMPOSITE_MODES:
        for index, position_m in enumerate(REFLECTORS_M):
            bound = mutual_leakage_bound(mode, index)
            peak = reflector_peak_sqrt_w(mode, index)
            print(
                f"{mode} reflector {position_m}: expected peak {peak:.6e} sqrt(W), mutual "
                f"leakage <= {20 * math.log10(bound):.1f} dB ({20 * math.log10(1 + bound):.3f} dB)"
            )
            assert 20 * math.log10(1 + bound) <= MUTUAL_LEAKAGE_MAX_DB, (mode, position_m, bound)
    gains = td_sampling_gains(np.linalg.norm(SRP_M - radar_m, axis=1))
    print(f"TD sampling gain at the SRP {20 * math.log10(abs(np.mean(gains))):+.4f} dB")

    # FD/TD brightest-1 % mean: the model's pieces, its families and the tolerance.
    # The vectorized responses are the closed forms above: the cross-range Dirichlet at
    # cross_range_cycles, and |range_profile| of a unit point is |K|.
    for source_m in ((0.25, 1000.0, 0.0), (1.5, 1011.5, 0.0)):  # off the columns (s != 0)
        cycles = np.array([cross_range_cycles(source_m, (x, source_m[1], 0.0)) for x in x_m])
        dirichlet = np.sin(SCALE_PULSES * np.pi * cycles) / (SCALE_PULSES * np.sin(np.pi * cycles))
        response = cross_range_response(source_m[0], source_m[1])
        assert np.allclose(response, dirichlet, rtol=0, atol=1e-9), source_m
    for mode in COMPOSITE_MODES:
        profile = range_profile(mode, [SRP_M[1]], [1.0])
        assert np.allclose(np.abs(profile), range_kernel(mode, SRP_M[1] - y_m), atol=1e-9), mode
    families = fd_td_mean_families_db()
    tolerance_db = fd_td_mean_tolerance_db()
    for key in ("point", "line", "pair"):
        low_db, high_db = families[key]
        print(f"FD/TD brightest-1 % mean, {key} family: TD - FD {low_db:+.3f} to {high_db:+.3f} dB")
    print(f"FD/TD brightest-1 % mean tolerance {tolerance_db:.3f} dB")
    # An isolated point gives TD - FD of +1.59 to +1.87 dB (TD's wider mainlobe skirt); a
    # factor-2 error in one mode moves any point-like value out of the band, either sign.
    point_low_db, point_high_db = families["point"]
    assert point_low_db >= 1.55 and point_high_db <= 1.9, families
    assert point_high_db + tolerance_db < MODE_ERROR_DETECTABLE_DB, (families, tolerance_db)
    assert tolerance_db - point_low_db < MODE_ERROR_DETECTABLE_DB, (families, tolerance_db)

    # Configs: both sources wired, no authored capacity, limits sized, YAML round trip.
    for mode in COMPOSITE_MODES:
        points = build_points_config(mode)
        assert not numeric_strings(points), numeric_strings(points)
        for method in COMPOSITE_METHODS:
            composite = build_composite_config(mode, method)
            mesh = build_mesh_config(mode, method)
            columns = composite_mesh_columns(method)
            for config in (composite, mesh):
                assert not numeric_strings(config), numeric_strings(config)
                text = yaml.dump(config, Dumper=_ConfigDumper, sort_keys=False)
                assert yaml.load(text, Loader=_ConfigLoader) == config
            stages = composite["stages"]
            assert stages["scatter"]["type"] == SCATTER
            assert stages[COMPLEX_STAGE]["type"] == SCATTER
            assert stages[COMPLEX_STAGE]["models"]["mechanism"] == [MECHANISM_MODEL]
            assert (
                mechanism_type(composite, stages["scatter"]) == "curf.simulation.scattering.points"
            )
            for flow in (
                ["scatter.carrier", "synthesize.carrier"],
                ["schedule.pulse", "scatter.pulse"],
                [f"{COMPLEX_STAGE}.carrier", "synthesize.carrier_1"],
                ["schedule.pulse", f"{COMPLEX_STAGE}.pulse"],
            ):
                assert flow in composite["flows"], flow
            for config in (points, composite, mesh):
                authored = [name for name, stage in config["stages"].items() if "capacity" in stage]
                assert not authored, f"stages derive their capacities: {authored}"
            scene = composite["models"][point_scene_model(composite)]["params"]
            assert scene["targets"] == reflector_targets()
            assert scene["target_capacity"] == len(REFLECTORS_M)
            rows = SCALE_TX_PER_BLOCK * (columns + len(REFLECTORS_M))
            assert composite["execution"]["work_limits"]["max_carriers"] >= rows
            assert composite["execution"]["work_limits"]["max_paths"] >= rows
            # The mesh-only writer records the mesh carriers: entry_pos fits the file limit.
            assert SCALE_TX_PER_BLOCK * columns * 24 <= WRITER_FILE_LIMIT_BYTES, method
            print(
                f"{mode} {method}: mesh columns <= {columns}, budgets "
                f"{composite['execution']['device_budget_bytes'] >> 20} MiB device, "
                f"{composite['execution']['pinned_budget_bytes'] >> 20} MiB pinned"
            )


# ---------------------------------------------------------------------------
# Runs, timing and written images
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", COMPOSITE_RUNS, ids=lambda case: case.name)
def test_composite_runs_complete_within_budget(composite_runs, case):
    """Every run completes its 4 blocks within its declared budgets; timing is recorded.

    The complete final image is written under the complex-scene-cpp example's data/output.
    """
    measured = composite_runs(case.mode, case.scene, case.method)
    execution = case.config()["execution"]
    assert len(measured.measurement["block_wall_s"]) == SCALE_PULSES // SCALE_TX_PER_BLOCK
    plan = measured.measurement["memory_plan"]
    assert plan is not None, "curf-run --memory-plan wrote no plan"
    assert plan["device_required"] <= execution["device_budget_bytes"], plan
    assert plan["pinned_required"] <= execution["pinned_budget_bytes"], plan
    example_output = ROOT / "examples/synthetic-aperture-radar/complex-scene-cpp/data/output"
    assert measured.run.directory.is_relative_to(example_output), measured.run.directory
    picture = test_sar.Image(measured.run)  # asserts one complete final image
    assert picture.magnitude.shape == SCALE_GRID_SHAPE
    assert picture.magnitude.max() > 0
    print(describe(measured))


# ---------------------------------------------------------------------------
# Reflectors inside the composite (the PO mesh checks)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("index", range(len(REFLECTORS_M)))
@pytest.mark.parametrize("mode", COMPOSITE_MODES)
@pytest.mark.parametrize("method", RUN_METHODS)
def test_reflector_peak_in_composite(composite_runs, mode, method, index):
    """Each reflector peaks on its pixel (+-0.5 pixel) with the radar-equation amplitude (0.2 dB).

    The local peak is the largest pixel of the 5 x 5 window about the predicted pixel; it
    must be the center. The boat's leakage into that window is measured on the mesh-only
    image of the same mode and method: its largest magnitude there, over the expected
    peak, must stay within SHIP_LEAKAGE_MAX_DB, so the 0.2 dB check tests the reflector
    rather than the boat.
    """
    position_m = REFLECTORS_M[index]
    composite = test_sar.Image(composite_runs(mode, "composite", method).run)
    mesh = test_sar.Image(composite_runs(mode, "mesh", method).run)
    points = test_sar.Image(composite_runs(mode, "points").run)
    pixel = predicted_pixel(composite, position_m)
    assert predicted_pixel(mesh, position_m) == pixel

    expected = reflector_peak_sqrt_w(mode, index)
    ship_leakage = float(window(mesh.magnitude, pixel).max()) / expected
    mutual = mutual_leakage_bound(mode, index)

    values = window(composite.magnitude, pixel)
    local = np.unravel_index(int(values.argmax()), values.shape)
    iy, ix = pixel
    offsets = (
        parabolic_offset(composite.magnitude[:, ix], iy),
        parabolic_offset(composite.magnitude[iy, :], ix),
    )
    value = float(composite.magnitude[pixel])
    difference_db = decibels(value / expected)
    points_db = decibels(float(points.magnitude[pixel]) / expected)
    print(
        f"{mode} {method} reflector {position_m}: pixel {pixel}, sub-pixel (y, x) "
        f"{offsets[0]:+.3f} {offsets[1]:+.3f}, {difference_db:+.4f} dB (points only "
        f"{points_db:+.4f} dB), ship leakage {decibels(ship_leakage):.1f} dB, mutual bound "
        f"{decibels(mutual):.1f} dB"
    )
    assert decibels(1 + ship_leakage) <= SHIP_LEAKAGE_MAX_DB, "the boat leaks into the window"
    assert tuple(int(i) for i in local) == (REFLECTOR_WINDOW_PX, REFLECTOR_WINDOW_PX), local
    position = composite.scene_m[pixel]
    assert abs(position[0] - position_m[0]) < 0.5 * composite.pixel_m[0]
    assert abs(position[1] - position_m[1]) < 0.5 * composite.pixel_m[1]
    assert abs(difference_db) <= REFLECTOR_PEAK_DB_TOLERANCE


# ---------------------------------------------------------------------------
# Superposition: the two carrier sources combine linearly
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", COMPOSITE_MODES)
@pytest.mark.parametrize("method", RUN_METHODS)
def test_composite_is_the_sum_of_its_sources(composite_runs, mode, method):
    """composite = points only + mesh only, for the received signal and the final image.

    max |C - (P + M)| / max |C| <= 1e-3 for both. The mesh-only part must be at least ten
    times the tolerance (max |M| / max |C|), so a dropped, doubled or rescaled source fails.
    """
    runs = {
        scene: composite_runs(mode, scene, method).run for scene in ("composite", "points", "mesh")
    }
    signals = {scene: run_signal(run) for scene, run in runs.items()}
    images = {
        scene: test_sar.Image(run).values.astype(np.complex128) for scene, run in runs.items()
    }
    for label, values in (("signal", signals), ("image", images)):
        composite, points, mesh = values["composite"], values["points"], values["mesh"]
        assert composite.shape == points.shape == mesh.shape, label
        scale = float(np.max(np.abs(composite)))
        assert scale > 0, f"the composite {label} is all zero"
        relative = float(np.max(np.abs(composite - points - mesh))) / scale
        mesh_share = float(np.max(np.abs(mesh))) / scale
        points_share = float(np.max(np.abs(points))) / scale
        print(
            f"{mode} {method} {label}: max |C - P - M| / max |C| = {relative:.3e}; "
            f"max |M| / max |C| = {mesh_share:.3e}, max |P| / max |C| = {points_share:.3e}"
        )
        assert mesh_share >= SUPERPOSITION_DETECTABLE, (label, mesh_share)
        assert points_share >= SUPERPOSITION_DETECTABLE, (label, points_share)
        assert relative <= SUPERPOSITION_RTOL, (label, relative)


# ---------------------------------------------------------------------------
# The boat: footprint energy and FD/TD statistics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", COMPOSITE_MODES)
@pytest.mark.parametrize("method", RUN_METHODS)
def test_composite_ship_energy_inside_footprint(composite_runs, mode, method):
    """At least 80 % of the mesh-only image energy is in the boat's footprint +- one cell."""
    picture = test_sar.Image(composite_runs(mode, "mesh", method).run)
    _, cross_range_m = scale_resolution_m()
    margin = (cross_range_m, range_resolution_by_mode_m(mode))
    fraction = energy_fraction_inside(picture, footprint_box_m(composite_boat_case(method)), margin)
    print(f"{mode} {method}: boat peak {picture.peak()}, energy in the footprint {fraction:.4f}")
    assert fraction >= ENERGY_FRACTION_MINIMUM


@pytest.mark.parametrize("method", RUN_METHODS)
def test_composite_ship_statistics_agree_between_fd_and_td(composite_runs, method):
    """The mesh-only images' brightest-1 % mean (dBsm-equivalent) agrees, FD vs TD.

    Each image is referenced to its own 1 m^2 point at the SRP, which divides out the TD
    sampling gain; the tolerance is fd_td_mean_tolerance_db(). The threshold and the peak
    are printed as recorded values only: a rank-order
    threshold sits on the dominant return's mainlobe skirt, where TD's wider range
    response lifts it beyond any peak-amplitude bound.
    """
    stats = {
        mode: top_statistics_db(
            test_sar.Image(composite_runs(mode, "mesh", method).run), unit_point_peak_sqrt_w(mode)
        )
        for mode in COMPOSITE_MODES
    }
    tolerance_db = fd_td_mean_tolerance_db()
    for key in ("threshold_db", "peak_db"):
        print(
            f"{method} {key} (recorded): FD {stats['fd'][key]:+.3f}, TD {stats['td'][key]:+.3f}, "
            f"TD - FD {stats['td'][key] - stats['fd'][key]:+.3f} dB"
        )
    difference_db = stats["td"]["mean_db"] - stats["fd"]["mean_db"]
    print(
        f"{method} mean_db: FD {stats['fd']['mean_db']:+.3f}, TD {stats['td']['mean_db']:+.3f}, "
        f"TD - FD {difference_db:+.3f} dB (|.| <= {tolerance_db:.3f})"
    )
    assert abs(difference_db) <= tolerance_db, stats
