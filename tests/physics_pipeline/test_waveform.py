# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Waveform plug point with the out-of-tree example plug-in.

example.waveform.nlfm is a tangent-FM pulse, s(t) = exp(i phi(t)) on [0, T),
with instantaneous frequency f(t) = (B/2) tan(beta (2t/T - 1)) / tan(beta).
It hands synthesis a `sampled` form: a table at 8 times the receive rate that
synthesis interpolates with a cubic (Catmull-Rom) kernel. Pulse compression and
the SAR reference use its exact samples() at the receive rate.
example.waveform.sampled_code delivers real chips as a sampled form.

PD (static radar at the origin, as in test_pd): one static target whose
round-trip delay is FRACTION of a sample before sample 40, so every echo
sample falls between table nodes (table position 8 i + 2.4).
- The range-Doppler peak is at (zero Doppler, sample 40) and equals
  0.8739 * |G| * sum(Hamming) * V: V the radar-equation voltage and
  G = sum_i s((i + FRACTION) dt) conj(s(i dt)) the waveform's matched gain at
  that delay, from the exact law (G = sum |s_i|^2 = 32 at zero delay).
- Every echo sample has |.| = V.

SAR TD (the spotlight geometry of test_sar) with the nlfm pulse in place of the
LFM: the image peak is at the target pixel. The 20 MHz pulse resolves 7.5 m in
range, so on test_sar's 0.05 m raster the peak's range neighbors differ by
about 2e-5 and centimeter-level effects of sampling a pulse whose spectrum is
not flat decide the brightest pixel; this test uses SAR_PIXEL_M = 0.25 m
(1/30 of the resolution) so the pixel is a meaningful focus criterion.

Interpolation check: Barker-13 as example.waveform.sampled_code against
cuRF's exact phase-code form, PD raw IQ, relative L2 <= 1e-3. With the
quarter-sample geometry of test_pd every receive sample sits two table nodes
into its chip, so each cubic stencil stays inside one chip; this checks the
sampled path's origin, rate, support and amplitude, not the error at a chip
discontinuity (which a cubic cannot follow).

Tolerances. Catmull-Rom interpolation at fraction u
between nodes h apart has the leading error h^3 s'''(t) u (1-u) (1-2u) / 6,
at most 0.0962 h^3 max|s'''| / 6. For s = exp(i phi),
|s'''| <= |phi'''| + 3 |phi'| |phi''| + |phi'|^3, largest at the pulse edges.
interpolation_bound() evaluates this for the configured pulse (about 1e-4 of
the unit amplitude at h = 1.25 ns); the PD amplitude and peak tolerances are
twice that bound (higher-order terms) plus test_pd's 1e-5 for float32 storage
and FFTs.
"""

import math

import curf_pipeline  # on sys.path via conftest
import numpy as np
import pytest
from radar_physics import SPEED_OF_LIGHT_MPS
from test_pd import (
    BARKER13,
    COMPRESSION_SCALE,
    PD,
    RANGE_SAMPLE,
    RCS_M2,
    TX_LOSS,
    Radar,
    raw_iq,
    target_override,
)
from test_sar import (
    GRID_SIZE,
    PIXEL_M,
    TARGET_INDEX,
    TARGET_M,
    TD,
    Image,
    scene_overrides,
)

ROOT = curf_pipeline.ROOT

FLOAT_RTOL = 1e-5
FRACTION = 0.3  # echo delay before RANGE_SAMPLE, in samples
OVERSAMPLE = 8
BETA_RAD = 1.2
PD_DURATION_S = 3.2e-7  # 32 receive samples
PD_BANDWIDTH_HZ = 4.0e7
SAR_DURATION_S = 8.0e-7  # the LFM pulse of sar-td.yaml
SAR_BANDWIDTH_HZ = 2.0e7
INTERPOLATION_RTOL = 1e-3
SAR_PIXEL_M = 0.25


def nlfm_model(sample_rate_hz: float, duration_s: float, bandwidth_hz: float) -> str:
    """Inline model definition of example.waveform.nlfm for --set."""
    return (
        f"{{type: example.waveform.nlfm, params: {{sample_rate_hz: {sample_rate_hz!r}, "
        f"duration_s: {duration_s!r}, bandwidth_hz: {bandwidth_hz!r}, beta_rad: {BETA_RAD!r}, "
        f"oversample: {OVERSAMPLE}}}}}"
    )


def nlfm(t, duration_s: float, bandwidth_hz: float) -> np.ndarray:
    """The exact nlfm pulse s(t) = exp(i phi(t)) on [0, T), zero elsewhere.

    phi(t) = -(pi B T) / (2 beta tan beta) ln(cos(beta (2t/T - 1)) / cos beta).
    """
    t = np.asarray(t, dtype=float)
    inside = (t >= 0) & (t < duration_s)
    x = BETA_RAD * (2 * np.clip(t, 0, duration_s) / duration_s - 1)
    scale = -np.pi * bandwidth_hz * duration_s / (2 * BETA_RAD * math.tan(BETA_RAD))
    phase = scale * (np.log(np.cos(x)) - math.log(math.cos(BETA_RAD)))
    return np.where(inside, np.exp(1j * phase), 0)


def interpolation_bound(duration_s: float, bandwidth_hz: float, step_s: float) -> float:
    """Leading Catmull-Rom error bound, relative to the unit pulse amplitude."""
    x = BETA_RAD  # |phi'|, |phi''| and |phi'''| peak at the pulse edges
    slope = 2 * BETA_RAD / duration_s
    half_band = bandwidth_hz / 2 / math.tan(BETA_RAD)
    sec2 = 1 / math.cos(x) ** 2
    phi1 = 2 * math.pi * half_band * math.tan(x)
    phi2 = 2 * math.pi * half_band * slope * sec2
    phi3 = 2 * math.pi * half_band * slope**2 * 2 * sec2 * math.tan(x)
    third_derivative = phi3 + 3 * phi1 * phi2 + phi1**3
    worst_u = 0.5 - 0.5 / math.sqrt(3)
    kernel = worst_u * (1 - worst_u) * (1 - 2 * worst_u)  # 0.0962
    return step_s**3 * third_derivative * kernel / 6


# --------------------------------------------------------------------------
# PD
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def radar() -> Radar:
    """The PD radar of test_pd."""
    return Radar(PD)


@pytest.fixture(scope="module")
def nlfm_range_m(radar) -> float:
    """Range whose round-trip delay is FRACTION of a sample before RANGE_SAMPLE."""
    return radar.range_origin_m + (RANGE_SAMPLE - FRACTION) * radar.range_bin_m


@pytest.fixture(scope="module")
def pd_nlfm(run_with_example, radar, nlfm_range_m):
    """PD run with the nlfm pulse and one static target at nlfm_range_m."""
    model = nlfm_model(1 / radar.sample_step_s, PD_DURATION_S, PD_BANDWIDTH_HZ)
    return run_with_example(
        PD,
        "waveform-pd-nlfm",
        [
            f"models.pd_waveform={model}",
            target_override([nlfm_range_m, 0, 0], [0, 0, 0]),
            f"models.pd_timing.params.tx_loss={TX_LOSS!r}",
        ],
    )


def test_pd_nlfm_peak_and_radar_equation(pd_nlfm, radar, nlfm_range_m):
    """RDM peak at (zero Doppler, sample 40) = 0.8739 |G| sum(Hamming) V."""
    step = radar.sample_step_s
    samples = round(PD_DURATION_S / step)
    tolerance = 2 * interpolation_bound(PD_DURATION_S, PD_BANDWIDTH_HZ, step / OVERSAMPLE)
    tolerance += FLOAT_RTOL

    # The valid compression crop has samples - L + 1 range bins for L taps.
    rdm = pd_nlfm.tensor("block-0-rdmap.c64").reshape(radar.pulses, radar.samples - samples + 1)
    peak = np.unravel_index(np.argmax(np.abs(rdm)), rdm.shape)
    assert tuple(peak) == (radar.doppler_zero_bin, RANGE_SAMPLE)

    # Range bin from the round-trip delay: the echo starts FRACTION of a
    # sample before RANGE_SAMPLE.
    delay_samples = (2 * nlfm_range_m / SPEED_OF_LIGHT_MPS - radar.axis0_s) / step
    assert math.ceil(delay_samples) == RANGE_SAMPLE

    voltage = radar.echo_voltage(nlfm_range_m, nlfm_range_m, RCS_M2, TX_LOSS)
    times = np.arange(samples) * step
    gain = np.sum(
        nlfm(times + FRACTION * step, PD_DURATION_S, PD_BANDWIDTH_HZ)
        * np.conj(nlfm(times, PD_DURATION_S, PD_BANDWIDTH_HZ))
    )
    expected = COMPRESSION_SCALE * abs(gain) * np.sum(radar.hamming()) * voltage
    measured = abs(rdm[peak])
    print(
        f"nlfm PD peak: measured {measured:.7e}, expected {expected:.7e}, "
        f"rel {measured / expected - 1:.2e}, tolerance {tolerance:.2e}, |G| {abs(gain):.5f} "
        f"of {samples}"
    )
    assert measured == pytest.approx(expected, rel=tolerance)

    iq = raw_iq(pd_nlfm, radar)[0]
    echo = iq[:, RANGE_SAMPLE : RANGE_SAMPLE + samples]
    np.testing.assert_allclose(np.abs(echo), voltage, rtol=tolerance)
    outside = np.delete(iq, np.s_[RANGE_SAMPLE : RANGE_SAMPLE + samples], axis=1)
    assert np.max(np.abs(outside)) <= 1e-6 * voltage


def test_pd_sampled_barker_matches_exact_code(run_pipeline, run_with_example, radar):
    """Barker-13 as a sampled form gives the exact form's raw IQ to 1e-3 relative L2."""
    range_m = radar.quarter_sample_early_range(RANGE_SAMPLE)
    common = [
        target_override([range_m, 0, 0], [0, 0, 0]),
        f"models.pd_timing.params.tx_loss={TX_LOSS!r}",
    ]
    chips = ", ".join(repr(float(c)) for c in BARKER13)
    sampled_model = (
        f"{{type: example.waveform.sampled_code, params: {{chips: [{chips}], "
        f"chip_duration_s: {radar.sample_step_s!r}, oversample: {OVERSAMPLE}}}}}"
    )
    exact = run_pipeline(PD, "waveform-pd-barker-exact", common)
    sampled = run_with_example(
        PD,
        "waveform-pd-barker-sampled",
        [f"models.pd_waveform={sampled_model}", *common],
    )
    reference = raw_iq(exact, radar).astype(np.complex128)
    candidate = raw_iq(sampled, radar).astype(np.complex128)
    relative_l2 = np.linalg.norm(candidate - reference) / np.linalg.norm(reference)
    print(f"sampled Barker-13 against the exact form: relative L2 {relative_l2:.3e}")
    assert relative_l2 <= INTERPOLATION_RTOL


# --------------------------------------------------------------------------
# SAR TD
# --------------------------------------------------------------------------


def test_sar_td_nlfm_peak_at_target(run_with_example):
    """The TD image of the nlfm pulse peaks at the target pixel."""
    models = curf_pipeline.load_yaml(ROOT / TD)["models"]
    rate_hz = 1 / float(models["timing"]["params"]["axis_step"])
    model = nlfm_model(rate_hz, SAR_DURATION_S, SAR_BANDWIDTH_HZ)
    origin = [TARGET_M[i] - TARGET_INDEX * SAR_PIXEL_M for i in range(2)]
    grid = [
        f"stages.process.params.dx={SAR_PIXEL_M!r}",
        f"stages.process.params.dy={SAR_PIXEL_M!r}",
        f"stages.process.params.grid_origin_m=[{origin[0]!r}, {origin[1]!r}, 0.0]",
    ]
    # test_sar's scene and grid size, with the coarser pixel.
    replaced = (
        "stages.process.params.dx=",
        "stages.process.params.dy=",
        "stages.process.params.grid_",
    )
    overrides = [o for o in scene_overrides(1.0) if not o.startswith(replaced)]
    assert len(overrides) == len(scene_overrides(1.0)) - 3 and SAR_PIXEL_M > PIXEL_M
    picture = Image(
        run_with_example(
            TD, "waveform-sar-td-nlfm", [*overrides, *grid, f"models.waveform={model}"]
        )
    )
    assert picture.magnitude.shape == (GRID_SIZE, GRID_SIZE)
    assert picture.peak() == (TARGET_INDEX, TARGET_INDEX)
