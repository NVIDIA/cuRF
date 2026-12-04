# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SAR physics checks for the spotlight example, FD (stepped frequency) and TD.

One stationary point target sits off the scene center (the SRP). The platform
is sped up so the 8-pulse aperture resolves about 1 m in cross-range, and the
3x3 example image is enlarged to a fine raster around the target. The final
image is compared with closed-form SAR physics: focus position, range and
cross-range impulse widths, the radar-equation peak amplitude, and FD/TD
agreement.

Geometry: the platform flies along +x at z = 0 and looks along +y, so image x
is cross-range and image y is range. The look angle to the target is about
1 mrad, so the axes differ from the exact range/cross-range directions by a
cosine of 1 - 6e-7, which is negligible.
"""

import json
import math
from pathlib import Path

import curf_pipeline  # on sys.path via conftest
import numpy as np
import pytest
from radar_physics import SPEED_OF_LIGHT_MPS, received_amplitude_sqrt_w

ROOT = Path(__file__).resolve().parents[2]
FD = "examples/simulation/scenarios/sar/spotlight/config/sar-fd.yaml"
TD = "examples/simulation/scenarios/sar/spotlight/config/sar-td.yaml"
C = SPEED_OF_LIGHT_MPS

# Platform speed along +x. With the example's 3 kHz PRF and 8 pulses the
# aperture is L = 8 * 5000 / 3000 = 13.3 m, so the cross-range resolution is
# about 1 m. The pulse spacing d = 1.67 m puts the first azimuth grating lobe
# at lambda*R/(2d) = 9 m from the target, far outside the 3 m grid.
SPEED_M_S = 5000.0
TARGET_M = (7.0, 1003.0, 0.0)  # off the SRP (0, 1000, 0) in both axes
PIXEL_M = 0.05  # 16 pixels across the 0.8 m range impulse response
GRID_SIZE = 61
TARGET_INDEX = 25  # the target pixel, deliberately not the grid center (30)

# FD frequency grid: 33 steps of 5 MHz (9.92..10.08 GHz), inside the 200 MHz
# chirp band where the LFM spectrum |W| is flat apart from its Fresnel ripple.
# The matched image weights each frequency by |W|^2, so this makes the range
# response that of a rectangular spectral window.
FD_FIRST_HZ = 9.92e9
FD_STEP_HZ = 5.0e6


def load_models(path: str) -> dict:
    """The models section of a config (the inputs every expectation is derived from)."""
    return curf_pipeline.load_yaml(ROOT / path)["models"]


def pulse_times_s(models: dict) -> np.ndarray:
    """Fixed-PRF transmit times: start + p / PRF."""
    timing = models["timing"]["params"]["timing"]
    return timing["start_time_s"] + np.arange(timing["pulse_count"]) / timing["prf_hz"]


def platform_positions_m(models: dict) -> np.ndarray:
    """Phase-center position at each pulse; TX and RX coincide (stop-and-hop)."""
    start = np.array(models["platform"]["params"]["position_m"], dtype=float)
    return start + np.outer(pulse_times_s(models), [SPEED_M_S, 0.0, 0.0])


def srp_doppler(models: dict) -> list[float]:
    """aFDOP, the SRP Doppler rate in s/s: -2 v.(pos - srp) / (|pos - srp| c).

    The FD timeline declares it per pulse and the run certifies it against the
    platform geometry, so it must follow the faster platform.
    """
    rates = []
    for position, srp in zip(
        platform_positions_m(models), models["timing"]["params"]["srp_scene_m"], strict=True
    ):
        delta = [float(position[i]) - srp[i] for i in range(3)]
        norm = math.sqrt(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2])
        leg = (SPEED_M_S * delta[0]) / norm
        rates.append(-(leg + leg) / C + 0.0)  # + 0.0 turns -0.0 into 0.0
    return rates


def scene_overrides(rcs_m2: float) -> list[str]:
    """Faster platform, one target, and a GRID_SIZE^2 grid with the target on a pixel."""
    n = GRID_SIZE
    origin = [TARGET_M[i] - TARGET_INDEX * PIXEL_M for i in range(2)]
    target = ", ".join(repr(v) for v in TARGET_M)
    return [
        f"models.platform.params.velocity_m_s=[{SPEED_M_S!r}, 0.0, 0.0]",
        f"models.scene.params.targets=[{{id: 1, position_m: [{target}],"
        f" velocity_m_s: [0, 0, 0], rcs_sqm: {rcs_m2!r}, coefficient: [1, 0]}}]",
        f"stages.process.params.nx={n}",
        f"stages.process.params.ny={n}",
        f"stages.process.params.dx={PIXEL_M!r}",
        f"stages.process.params.dy={PIXEL_M!r}",
        f"stages.process.params.grid_origin_m=[{origin[0]!r}, {origin[1]!r}, 0.0]",
    ]


def fd_overrides(rcs_m2: float = 1.0, window: str = "rectangular") -> list[str]:
    """Scene overrides plus the FD Doppler, frequency grid and image windows."""
    return scene_overrides(rcs_m2) + [
        "models.timing.params.sar_afdop=[{}]".format(
            ", ".join(repr(v) for v in srp_doppler(load_models(FD)))
        ),
        f"models.timing.params.axis0={FD_FIRST_HZ!r}",
        f"models.timing.params.axis_step={FD_STEP_HZ!r}",
        f"stages.process.params.frequency_window={{family: {window}}}",
        f"stages.process.params.pulse_window={{family: {window}}}",
    ]


class Image:
    """The final, complete SAR image of a run and its scene-frame pixel positions."""

    def __init__(self, run):
        data = run.files("block-*-product-data.c64le")
        assert len(data) == 1, f"expected one final image, found {data}"
        block = data[0].name.split("-")[1]
        meta_path = run.files(f"block-{block}-product-metadata.json")[0]
        meta = json.loads(meta_path.read_text())
        assert meta["complete"] and meta["contributing_windows"] == meta["collection_windows"]
        x_m = run.tensor(f"block-{block}-product-axis_x.f64le")
        y_m = run.tensor(f"block-{block}-product-axis_y.f64le")
        self.values = run.tensor(data[0].name).reshape(len(y_m), len(x_m))
        self.magnitude = np.abs(self.values.astype(np.complex128))
        # Pixel (ix, iy) lies at origin + axis_x[ix] * x_dir + axis_y[iy] * y_dir.
        origin = np.array(meta["grid_origin_scene_m"])
        self.scene_m = (
            origin
            + x_m[None, :, None] * np.array(meta["grid_x_direction"])
            + y_m[:, None, None] * np.array(meta["grid_y_direction"])
        )
        self.pixel_m = (x_m[1] - x_m[0], y_m[1] - y_m[0])

    def peak(self) -> tuple[int, int]:
        """(iy, ix) of the largest magnitude."""
        return np.unravel_index(int(self.magnitude.argmax()), self.magnitude.shape)


@pytest.fixture(scope="module")
def image(run_pipeline):
    """Run each configuration once per module and return its Image."""
    cache: dict[str, Image] = {}

    def get(name: str, config: str, overrides: list[str]) -> Image:
        if name not in cache:
            cache[name] = Image(run_pipeline(config, name, overrides))
        return cache[name]

    return get


def fd_image(image, rcs_m2: float = 1.0, window: str = "rectangular") -> Image:
    """The FD image of the off-center target."""
    return image(f"sar-fd-{window}-rcs{rcs_m2:g}", FD, fd_overrides(rcs_m2, window))


def td_image(image) -> Image:
    """The TD image of the same scene on the same grid."""
    return image("sar-td", TD, scene_overrides(1.0))


def window_weights(family: str, count: int) -> np.ndarray:
    """Return the image stage's symmetric window of `family` and length `count`.

    The core endpoint form for rectangular, hamming and hann (sar/collection.hpp,
    theta = 2 pi i/(N-1)); SciPy's for the shared signal tapers
    (include/curf/signal/taper.hpp) at the image stage's default parameters.
    """
    from scipy.signal import windows  # noqa: PLC0415

    theta = 2 * np.pi * np.arange(count) / max(count - 1, 1)
    if family == "rectangular":
        return np.ones(count)
    if family == "hamming":
        return 0.54 - 0.46 * np.cos(theta)
    if family == "hann":
        return 0.5 - 0.5 * np.cos(theta)
    if family == "taylor":
        return windows.taylor(count, nbar=4, sll=35, norm=True, sym=True)
    if family == "kaiser":
        return windows.kaiser(count, 6, sym=True)
    raise ValueError(family)


def half_power_width_cycles(weights: np.ndarray) -> float:
    """Full -3 dB width, in cycles per sample step, of |sum_n w_n exp(i 2 pi n s)|.

    This is the discrete (Dirichlet-type) form of the textbook 0.886/N for a
    rectangular window (1.30/N for Hamming); it is exact for N samples.
    """
    n = np.arange(len(weights))

    def power(s: float) -> float:
        return abs(np.sum(weights * np.exp(2j * np.pi * n * s))) ** 2 / np.sum(weights) ** 2

    low, high = 0.0, 0.5 / len(weights)
    while power(high) > 0.5:
        high *= 1.5
    for _ in range(80):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if power(middle) > 0.5 else (low, middle)
    return 2 * low


def measured_half_power_width_m(cut: np.ndarray, peak: int, pixel_m: float) -> float:
    """-3 dB width of a magnitude cut, from linear interpolation of the power."""
    power = (cut / cut[peak]) ** 2
    edges = []
    for step in (-1, 1):
        i = peak
        while power[i + step] > 0.5:
            i += step
        fraction = (power[i] - 0.5) / (power[i] - power[i + step])
        edges.append((i + step * fraction) * pixel_m)
    return abs(edges[1] - edges[0])


def aperture_ranges_m(models: dict) -> np.ndarray:
    """Monostatic platform-to-target range at each pulse."""
    return np.linalg.norm(np.array(TARGET_M) - platform_positions_m(models), axis=1)


def expected_range_width_m(window: str) -> float:
    """FD range -3 dB width s3 c / (2 df) of the window over the FD frequencies."""
    count = load_models(FD)["timing"]["params"]["sample_count"]
    return half_power_width_cycles(window_weights(window, count)) * C / (2 * FD_STEP_HZ)


def expected_cross_range_width_m(window: str) -> float:
    """Cross-range -3 dB width s3 lambda R / (2 d) of the window over the pulses."""
    models = load_models(FD)
    timing = models["timing"]["params"]
    pulses = timing["timing"]["pulse_count"]
    spacing_m = SPEED_M_S / timing["timing"]["prf_hz"]
    wavelength_m = C / timing["carrier_hz"]
    range_m = float(np.mean(aperture_ranges_m(models)))
    return (
        half_power_width_cycles(window_weights(window, pulses))
        * wavelength_m
        * range_m
        / (2 * spacing_m)
    )


# ---------------------------------------------------------------------------
# 1. Focus position
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["fd", "td"])
def test_peak_focuses_at_target_position(image, mode):
    """The brightest pixel is the one whose scene coordinate is the target.

    The target lies on a pixel center, so focusing must put the peak exactly
    there: its (x, y) agrees with the target within half a pixel.
    """
    picture = fd_image(image) if mode == "fd" else td_image(image)
    iy, ix = picture.peak()
    position = picture.scene_m[iy, ix]
    assert abs(position[0] - TARGET_M[0]) < 0.5 * picture.pixel_m[0], (position, TARGET_M)
    assert abs(position[1] - TARGET_M[1]) < 0.5 * picture.pixel_m[1], (position, TARGET_M)
    assert (iy, ix) == (TARGET_INDEX, TARGET_INDEX)


# ---------------------------------------------------------------------------
# 2. and 3. Range and cross-range resolution
# ---------------------------------------------------------------------------

# Tolerances for the -3 dB widths. The expected widths are the exact discrete
# window responses, and linear interpolation of the half-power crossings on
# the 0.05 m grid adds < 0.1 %. Range also sees the Fresnel ripple of the LFM
# |W|^2 weighting (time-bandwidth 400; up to ~10 % near the processed band
# edges), which moves the width by about 0.5 %. Cross-range has no such
# ripple; the 1.6 % fractional bandwidth spreads it only to second order.
RANGE_WIDTH_RTOL = 0.01
CROSS_RANGE_WIDTH_RTOL = 0.003


@pytest.mark.parametrize("window", ["rectangular", "hamming", "taylor", "kaiser"])
def test_range_resolution(image, window):
    """Range -3 dB width = s3 c / (2 df), the discrete form of 0.886 c / (2 B).

    A range shift dr changes the phase of frequency f_k = f0 + k df by
    2 pi f_k 2 dr / c, i.e. s = 2 df dr / c cycles per step, so a width of s3
    cycles is s3 c / (2 df) meters. With s3 = 0.886 / N (rectangular, large N)
    this is 0.886 c / (2 B), B = N df = 165 MHz -> 0.805 m; Hamming gives 1.21 m.
    """
    expected_m = expected_range_width_m(window)
    picture = fd_image(image, window=window)
    iy, ix = picture.peak()
    measured_m = measured_half_power_width_m(picture.magnitude[:, ix], iy, picture.pixel_m[1])
    print(f"range {window}: measured {measured_m:.4f} m, expected {expected_m:.4f} m")
    assert measured_m == pytest.approx(expected_m, rel=RANGE_WIDTH_RTOL)


@pytest.mark.parametrize("window", ["rectangular", "hamming", "taylor", "kaiser"])
def test_cross_range_resolution(image, window):
    """Cross-range -3 dB width = s3 lambda R / (2 d), the discrete 0.886 lambda R / (2 L).

    A cross-range shift dx changes the two-way phase of pulse p (along-track
    position p d) by 2 pi 2 p d dx / (lambda R), i.e. s = 2 d dx / (lambda R)
    cycles per pulse, so a width of s3 cycles is s3 lambda R / (2 d) meters.
    With s3 = 0.886 / P (rectangular, large P) this is 0.886 lambda R / (2 L),
    L = P d = P v / PRF = 13.3 m -> 1.00 m (exact 8-pulse form 1.006 m).
    """
    expected_m = expected_cross_range_width_m(window)
    picture = fd_image(image, window=window)
    iy, ix = picture.peak()
    measured_m = measured_half_power_width_m(picture.magnitude[iy, :], ix, picture.pixel_m[0])
    print(f"cross-range {window}: measured {measured_m:.4f} m, expected {expected_m:.4f} m")
    assert measured_m == pytest.approx(expected_m, rel=CROSS_RANGE_WIDTH_RTOL)


# ---------------------------------------------------------------------------
# 5. Peak magnitude (documented normalization)
# ---------------------------------------------------------------------------


def expected_peak_sqrt_w(models: dict, rcs_m2: float) -> float:
    """Image value at the target, in sqrt(W).

    The image is sum_pk a_p b_k conj(w_k) Z_pk e^{...} / (sum a * sum b |w|^2)
    (docs/explanation/simulation/physics/sar-imaging.md) and at the target Z_pk = A_p w_k,
    so the peak is the mean (rectangular a) of the received field amplitude
    A_p = sqrt(Pt Gt / L_tx) sqrt(sigma) sqrt(Gr) lambda / sqrt(4 pi) / (4 pi R_p^2)
    with lambda at the carrier and R_p the monostatic range of pulse p.
    """
    timing = models["timing"]["params"]
    ranges_m = aperture_ranges_m(models)
    amplitude = received_amplitude_sqrt_w(
        timing["peak_power_w"],
        models["tx_pattern"]["params"]["power_gain"],
        models["rx_pattern"]["params"]["power_gain"],
        rcs_m2,
        C / timing["carrier_hz"],
        ranges_m,
        ranges_m,
        models["timing"]["params"]["tx_loss"],
    )
    return float(np.mean(amplitude))


# float32 image, history and matched weights (c64) with double accumulation:
# a few float32 ulps (6e-8 each) end to end; measured agreement is ~1e-8.
PEAK_RTOL = 1e-6


@pytest.mark.parametrize("rcs_m2", [1.0, 4.0])
def test_fd_peak_matches_radar_equation(image, rcs_m2):
    """The documented normalization makes the focused peak the received amplitude."""
    picture = fd_image(image, rcs_m2=rcs_m2)
    measured = picture.magnitude[picture.peak()]
    expected = expected_peak_sqrt_w(load_models(FD), rcs_m2)
    print(f"FD peak rcs {rcs_m2}: measured {measured:.7e}, expected {expected:.7e}")
    assert measured == pytest.approx(expected, rel=PEAK_RTOL)


def test_fd_peak_scales_with_sqrt_rcs(image):
    """Field amplitude is linear in sqrt(RCS): quadrupling RCS doubles the peak."""
    small, large = fd_image(image, rcs_m2=1.0), fd_image(image, rcs_m2=4.0)
    ratio = large.magnitude[large.peak()] / small.magnitude[small.peak()]
    assert ratio == pytest.approx(2.0, rel=PEAK_RTOL)


# ---------------------------------------------------------------------------
# 4. FD versus TD
# ---------------------------------------------------------------------------

# Both paths divide by their own sum(a) * sum(b |w|^2) with w = W / Tref (FD:
# continuous LFM spectrum; TD: left-ZOH transform of the sampled reference
# pulse), so both peaks are the same received field amplitude in sqrt(W) and
# no normalization factor separates them. What differs is TD's finite
# sampling: the echo is the continuous pulse sampled at a delay that is not a
# whole number of samples, while the matched reference is the pulse sampled
# on the grid. td_sampling_gain() evaluates that documented finite law, which
# costs 0.24 % here. The tolerance is the float32 storage bound used for FD.
TD_RTOL = PEAK_RTOL


def zoh_spectrum(samples: np.ndarray, origin_s: float, models: dict) -> np.ndarray:
    """The TD-to-FD map of sar_reference.hpp on the K selected bins q.

    dt sinc(pi nu dt) exp(-i pi nu dt) exp(-i 2 pi nu t0) sum_n y[n] exp(-i 2 pi q n / F),
    with nu = q / (F dt).
    """
    dt = models["timing"]["params"]["axis_step"]
    reference = models["reference"]["params"]
    fft_length = reference["fft_length"]
    bins = reference["first_bin"] + np.arange(reference["frequency_count"])
    nu = bins / (fft_length * dt)
    dft = np.exp(-2j * np.pi * np.outer(bins, np.arange(len(samples))) / fft_length) @ samples
    return dt * np.sinc(nu * dt) * np.exp(-1j * np.pi * nu * dt - 2j * np.pi * nu * origin_s) * dft


def td_sampling_gain(models: dict) -> float:
    """TD peak / received amplitude for this geometry, from the finite TD law.

    LFM baseband pulse s(t) = exp(i 2 pi (k t^2 / 2 - B t / 2)) on [0, T)
    (src/simulation/radio/device_math.cuh). Pulse p's echo is y[n] = s(t0 + n dt - tau_p),
    tau_p = 2 R_p / c (stop-and-hop), and the reference is s(m dt). At the
    target pixel the image applies conj(W) and the refocus exp(+i 2 pi nu tau_p),
    normalized by sum |W|^2; for an on-grid delay the gain is exactly 1.
    """
    timing = models["timing"]["params"]
    waveform = models["waveform"]["params"]
    duration_s, bandwidth_hz = waveform["duration"], waveform["bandwidth"]
    dt, t0 = timing["axis_step"], timing["axis0"]

    def pulse(t):
        inside = (t >= 0) & (t < duration_s)
        cycles = 0.5 * (bandwidth_hz / duration_s) * t * t - 0.5 * bandwidth_hz * t
        return np.where(inside, np.exp(2j * np.pi * cycles), 0)

    reference = zoh_spectrum(pulse(np.arange(round(duration_s / dt)) * dt), 0.0, models)
    nu = (
        models["reference"]["params"]["first_bin"]
        + np.arange(models["reference"]["params"]["frequency_count"])
    ) / (models["reference"]["params"]["fft_length"] * dt)
    gains = []
    for delay_s in 2 * aperture_ranges_m(models) / C:
        echo = pulse(t0 + np.arange(timing["sample_count"]) * dt - delay_s)
        spectrum = zoh_spectrum(echo, t0, models)
        matched = np.sum(np.conj(reference) * spectrum * np.exp(2j * np.pi * nu * delay_s))
        gains.append(matched / np.sum(np.abs(reference) ** 2))
    return float(abs(np.mean(gains)))


def test_td_peak_matches_radar_equation(image):
    """TD peak = received amplitude (as FD) times the finite sampling gain."""
    models = load_models(TD)
    picture = td_image(image)
    measured = picture.magnitude[picture.peak()]
    gain = td_sampling_gain(models)
    expected = expected_peak_sqrt_w(models, 1.0) * gain
    print(f"TD peak: measured {measured:.7e}, expected {expected:.7e} (sampling gain {gain:.6f})")
    assert measured == pytest.approx(expected, rel=TD_RTOL)


def test_padded_td_image_with_partial_final_block(image):
    """Compare padded prime-length TD FFTs in 2/2/2/2 and 3/3/2 blocks."""
    models = load_models(TD)
    models["timing"]["params"]["sample_count"] = 255
    # Keep the RF span comparable to the stock case. On the qualified H100
    # configuration this long prime transform requires a separate work area.
    controls = {"fft_length": 4099, "first_bin": -512, "frequency_count": 1025}
    models["reference"]["params"].update(controls)
    overrides = scene_overrides(1.0) + ["models.timing.params.sample_count=255"]
    overrides += [f"models.reference.params.{key}={value}" for key, value in controls.items()]
    even = image("sar-td-padded-even", TD, overrides)

    template = curf_pipeline.load_yaml(ROOT / TD)["execution"]["blocks"][0]
    blocks = [
        dict(
            template,
            block_index=index,
            window_begin=template["window_begin"] + start,
            window_count=count,
        )
        for index, (start, count) in enumerate(((0, 3), (3, 3), (6, 2)))
    ]
    uneven = image(
        "sar-td-padded-uneven",
        TD,
        overrides
        + [
            f"execution.blocks={json.dumps(blocks)}",
            "execution.memory_plan.pulses_per_block=3",
            "execution.memory_plan.maximum_windows=3",
            "execution.work_limits.max_carriers=3",
        ],
    )
    assert uneven.peak() == even.peak()
    np.testing.assert_allclose(uneven.values, even.values, rtol=0, atol=2e-6 * even.magnitude.max())
    expected = expected_peak_sqrt_w(models, 1.0) * td_sampling_gain(models)
    assert uneven.magnitude[uneven.peak()] == pytest.approx(expected, rel=TD_RTOL)


def test_fd_and_td_images_agree(image):
    """Same scene, same grid: same focused pixel, and TD/FD = the TD sampling gain."""
    fd, td = fd_image(image), td_image(image)
    assert fd.peak() == td.peak()
    ratio = td.magnitude[td.peak()] / fd.magnitude[fd.peak()]
    gain = td_sampling_gain(load_models(TD))
    print(f"TD/FD peak ratio {ratio:.7f}, expected {gain:.7f}")
    assert ratio == pytest.approx(gain, rel=TD_RTOL)


# ---------------------------------------------------------------------------
# 7. Back-projection against the exact image
# ---------------------------------------------------------------------------

# Back-projection range-compresses each pulse with a zero-padded inverse FFT of
# length F = oversample * next_pow2(N) and interpolates the profile linearly.
# Referenced to the band center, the profile's frequencies are at most
# (N - 1)/(2F) cycles per sample, and linear interpolation of exp(i w t) errs by
# at most 1 - cos(w/2). So each pixel errs by at most 1 - cos(pi (N - 1)/(2F))
# of sum_p,k |c[p,k]|, which the target pixel sums coherently: the exact peak
# magnitude S. The fp64 anchored geometry (third-order remainder below 1e-9
# cycles on this grid), the c64 profile and the c64 output add under 6e-6 of S.
BACKPROJECTION_ALLOWANCE = 6e-6
BACKPROJECTION_MARGIN = 1.01

# The method line every SAR config carries; variants replace it.
EXACT_METHOD = "      method: exact\n"


def method_config(source: str, name: str, block: str) -> str:
    """`source` with its image method line replaced by `block`.

    The config is written beneath the example's data/output and regenerated
    on every run; returns its repo path.
    """
    text = (ROOT / source).read_text()
    assert text.count(EXACT_METHOD) == 1, source
    path = Path(source).parents[1] / "data/output/physics/generated" / f"{name}.yaml"
    (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / path).write_text(
        f"# Generated by test_sar.py from {source}; do not edit.\n"
        + text.replace(EXACT_METHOD, block)
    )
    return str(path)


def backprojection_block(oversample) -> str:
    """Process params lines selecting back-projection at `oversample`."""
    return (
        "      method: backprojection\n"
        "      backprojection:\n"
        f"        range_oversample: {oversample}\n"
    )


def backprojection_image(image, mode: str, oversample: int = 16, window: str = "rectangular"):
    """The FD or TD image of the same scene, formed by back-projection."""
    source = FD if mode == "fd" else TD
    overrides = fd_overrides(1.0, window) if mode == "fd" else scene_overrides(1.0)
    name = f"sar-{mode}-backprojection{oversample}-{window}"
    config = method_config(source, name, backprojection_block(oversample))
    return image(name, config, overrides)


def frequency_count(mode: str) -> int:
    """N: the FD steps, or the TD reference's selected FFT bins."""
    if mode == "fd":
        return load_models(FD)["timing"]["params"]["sample_count"]
    return load_models(TD)["reference"]["params"]["frequency_count"]


def interpolation_bound(count: int, oversample: int) -> float:
    """1 - cos(pi floor(N/2)/F), using the imported stored carrier bin."""
    fft_length = oversample * (1 << (count - 1).bit_length())
    return 1 - math.cos(math.pi * (count // 2) / fft_length)


@pytest.mark.parametrize("oversample", [4, 16])
@pytest.mark.parametrize("mode", ["fd", "td"])
def test_backprojection_matches_exact_within_interpolation_bound(image, mode, oversample):
    """|I_bp - I_exact| <= (interpolation bound + allowance) * S at every pixel."""
    exact = fd_image(image) if mode == "fd" else td_image(image)
    picture = backprojection_image(image, mode, oversample)
    peak = exact.magnitude.max()
    bound = BACKPROJECTION_MARGIN * (
        interpolation_bound(frequency_count(mode), oversample) + BACKPROJECTION_ALLOWANCE
    )
    error = np.abs(picture.values.astype(np.complex128) - exact.values.astype(np.complex128))
    print(f"{mode} oversample {oversample}: error {error.max() / peak:.3e} of S, bound {bound:.3e}")
    assert error.max() <= bound * peak
    assert picture.peak() == exact.peak() == (TARGET_INDEX, TARGET_INDEX)


@pytest.mark.parametrize("window", ["rectangular", "hamming"])
def test_backprojection_resolution(image, window):
    """Back-projected FD widths match the exact discrete window responses."""
    picture = backprojection_image(image, "fd", window=window)
    iy, ix = picture.peak()
    range_m = measured_half_power_width_m(picture.magnitude[:, ix], iy, picture.pixel_m[1])
    cross_m = measured_half_power_width_m(picture.magnitude[iy, :], ix, picture.pixel_m[0])
    assert range_m == pytest.approx(expected_range_width_m(window), rel=RANGE_WIDTH_RTOL)
    assert cross_m == pytest.approx(
        expected_cross_range_width_m(window), rel=CROSS_RANGE_WIDTH_RTOL
    )


def single_pulse_blocks() -> list[str]:
    """Overrides that split the FD collection into blocks of one pulse."""
    execution = curf_pipeline.load_yaml(ROOT / FD)["execution"]
    template = execution["blocks"][0]
    pulses = sum(block["window_count"] for block in execution["blocks"])
    fields = [key for key in template if key not in ("block_index", "window_begin")]
    blocks = []
    for index in range(pulses):
        items = [f"block_index: {index}", f"window_begin: {template['window_begin'] + index}"]
        items += [f"{key}: {1 if key == 'window_count' else template[key]}" for key in fields]
        blocks.append("{" + ", ".join(items) + "}")
    return [
        f"execution.blocks=[{', '.join(blocks)}]",
        "execution.memory_plan.pulses_per_block=1",
        "execution.memory_plan.maximum_windows=1",
    ]


@pytest.mark.parametrize("method", ["exact", "backprojection"])
def test_image_is_independent_of_block_size(run_pipeline, method):
    """Blocks of one pulse give the image of blocks of two.

    Exact continues each pixel's compensated sum in the same order, so the
    images are identical. Back-projection adds each block's fp64 sum to an
    fp64 accumulator; the c64 output rounding dominates: <= 2**-22 S.
    """
    block = EXACT_METHOD if method == "exact" else backprojection_block(16)
    name = f"sar-fd-{method}-blocks"
    two_run = run_pipeline(method_config(FD, name + "2", block), name + "2", fd_overrides())
    one_run = run_pipeline(
        method_config(FD, name + "1", block), name + "1", fd_overrides() + single_pulse_blocks()
    )
    advisory = "SAR image formation is using method: exact."
    for run in (two_run, one_run):
        stderr = (run.directory / "stderr.log").read_text()
        assert stderr.count(advisory) == (method == "exact")
        if method == "exact":
            assert f"[info] {advisory}" in stderr
    two, one = Image(two_run), Image(one_run)
    if method == "exact":
        assert np.array_equal(one.values, two.values)
    else:
        difference = np.abs(one.values.astype(np.complex128) - two.values.astype(np.complex128))
        assert difference.max() <= 2.0**-22 * two.magnitude.max()


@pytest.mark.parametrize(
    "name, block, message",
    [
        pytest.param("missing", "", "method", id="missing"),
        pytest.param(
            "settings-without-method",
            EXACT_METHOD + "      backprojection:\n        range_oversample: 16\n",
            "required with, and only with",
            id="settings-without-method",
        ),
        pytest.param("oversample", backprojection_block(12), "power of two", id="oversample"),
    ],
)
def test_image_method_settings_are_checked(rejected_pipeline, name, block, message):
    """A missing method, settings under exact and a non-power-of-two oversample fail."""
    config = method_config(FD, f"sar-fd-rejected-{name}", block)
    stderr = rejected_pipeline(config, f"sar-fd-rejected-{name}", fd_overrides())
    assert message in stderr, stderr[-2000:]


# ---------------------------------------------------------------------------
# 8. Large-batch stepped-FD synthesis against the direct sum
# ---------------------------------------------------------------------------

# A batch of at least 1024 carriers without echo history forms each carrier's
# terms once and sums the frequencies by recurrence (synthesis_kernels.cu,
# fd_recurrence); half of it stays below 1024 and keeps the direct sum.
MANY_TARGETS = 1100

# Recurrence and partial-sum rounding: each term errs by at most a few hundred
# ulps (16 recurrence steps, the per-thread sums, a 7-level tree and the group
# sum) of A_j |w_k|, and |w_k| <= 10 for a physical stepped-FD spectrum
# normalized to unit mean power: 1e-12 of sum_j A_j bounds it with margin.
RECURRENCE_ALLOWANCE = 1e-12


def many_targets_m(first: int, count: int) -> list[tuple[float, float, float, float]]:
    """(x, y, z, rcs) of targets first..first+count-1.

    Distinct positions over 40 m x 30 m around the SRP and RCS 0.5..2.3 m^2,
    so a skipped or repeated carrier changes the sum.
    """
    targets = []
    for k in range(first, first + count):
        x = -20.0 + 40.0 * ((k * 0.6180339887) % 1.0)
        y = 985.0 + 30.0 * k / MANY_TARGETS
        targets.append((x, y, 0.0, 0.5 + 0.3 * (k % 7)))
    return targets


def many_target_velocity_m_s(k: int) -> tuple[float, float, float]:
    """Velocity of target k for the moving TD case: up to 30 m/s in x and y."""
    return (30.0 * ((k * 0.7548776662) % 1.0 - 0.5), 30.0 * ((k * 0.5698402910) % 1.0 - 0.5), 0.0)


def many_target_config(
    name: str,
    first: int,
    count: int,
    source: str = FD,
    moving: bool = False,
    planned: bool = True,
) -> str:
    """`source` with targets first..first+count-1, at rest or moving.

    Too many targets for one --set argument, so the config is written beneath
    the example's data/output and regenerated on every run. `planned=False`
    drops execution.memory_plan: synthesis then has no scratch and keeps the
    direct sum at any carrier count (the example has no look-back), while the
    config's explicit blocks keep the same windows.
    """
    text = (ROOT / source).read_text()
    if not planned:
        plan = text.index("\n  memory_plan:\n") + 1
        plan_end = plan + len("  memory_plan:\n")
        while text.startswith("    ", plan_end):
            plan_end = text.index("\n", plan_end) + 1
        text = text[:plan] + text[plan_end:]
    start = text.index("      target_capacity: 1\n      targets:\n")
    end = text.index("  rcs:\n", start)
    targets = []
    for i, (x, y, z, rcs) in enumerate(many_targets_m(first, count)):
        velocity = many_target_velocity_m_s(first + i) if moving else (0.0, 0.0, 0.0)
        targets.append(
            f"{{id: {first + i + 1}, position_m: [{x!r}, {y!r}, {z!r}], "
            f"velocity_m_s: [{', '.join(repr(v) for v in velocity)}], "
            f"rcs_sqm: {rcs!r}, coefficient: [1, 0]}}"
        )
    body = f"      target_capacity: {count}\n      targets: [{', '.join(targets)}]\n"
    path = Path(source).parents[1] / "data/output/physics/generated" / f"{name}.yaml"
    (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / path).write_text(
        f"# Generated by test_sar.py from {source}; do not edit.\n"
        + text[:start]
        + body
        + text[end:]
    )
    return str(path)


def amplitude_sums_sqrt_w(models: dict) -> np.ndarray:
    """sum_j A_j at each pulse: the radar-equation amplitude of every target."""
    timing = models["timing"]["params"]
    positions = platform_positions_m(models)
    total = np.zeros(len(positions))
    for x, y, z, rcs in many_targets_m(0, MANY_TARGETS):
        ranges = np.linalg.norm(np.array([x, y, z]) - positions, axis=1)
        total += received_amplitude_sqrt_w(
            timing["peak_power_w"],
            models["tx_pattern"]["params"]["power_gain"],
            models["rx_pattern"]["params"]["power_gain"],
            rcs,
            C / timing["carrier_hz"],
            ranges,
            ranges,
            timing["tx_loss"],
        )
    return total


def test_large_fd_batch_matches_sum_of_direct_batches(run_pipeline):
    """FD signal of 1100 targets (recurrence) equals targets 0..549 plus 550..1099 (direct).

    Each run rounds its sum to c64 once, so the three roundings contribute at
    most 2**-23 (|B1| + |B2|); the recurrence adds RECURRENCE_ALLOWANCE of
    sum_j A_j at that pulse.
    """
    overrides = [o for o in fd_overrides() if not o.startswith("models.scene.params.targets=")]
    limits = [
        "execution.work_limits.max_carriers=1048576",
        "execution.work_limits.max_paths=1048576000",
    ]
    half = MANY_TARGETS // 2
    whole, first, second = (
        np.stack(
            run_pipeline(many_target_config(name, begin, count), name, overrides + limits).blocks(
                "signal-data.c64le"
            )
        ).astype(np.complex128)
        for name, begin, count in (
            ("sar-fd-many-all", 0, MANY_TARGETS),
            ("sar-fd-many-first", 0, half),
            ("sar-fd-many-second", half, MANY_TARGETS - half),
        )
    )
    # Blocks are flat [1, window, sample]; reshape to [pulse, sample].
    samples = load_models(FD)["timing"]["params"]["sample_count"]
    whole, first, second = (v.reshape(-1, samples) for v in (whole, first, second))
    sums = amplitude_sums_sqrt_w(load_models(FD))[:, None]
    bound = 1.01 * (2.0**-23 * (np.abs(first) + np.abs(second)) + RECURRENCE_ALLOWANCE * sums)
    error = np.abs(whole - (first + second))
    print(f"max error / bound {np.max(error / bound):.3e}")
    assert np.all(error <= bound)


# ---------------------------------------------------------------------------
# 9. Large-batch fast-time synthesis against the direct sum
# ---------------------------------------------------------------------------

# Fast time with an LFM or phase-coded pulse sums a large batch by sample
# recurrence (synthesis_kernels.cu, td_recurrence): each carrier's phase is
# quadratic in the sample index (linear for a phase code), started exactly at
# each tile of 16 samples and stepped by two complex products per sample; a
# phase code also multiplies each sample by its chip. Each term errs by a few
# hundred ulps of A_j (|s| = 1 for both pulses), as for stepped FD, so the
# same allowance bounds it. The moving case adds each carrier's in-pulse
# Doppler to the step.
TD_MOTION = "stages.synthesize.params.motion=intra_pulse_velocity"

# Pulses of the large-batch TD test: the example's LFM, Barker-13 and a
# 101-chip P4 code. The 15 ns chips do not divide the 10 ns sample spacing,
# so chip edges fall at every position inside a tile; the 1.5 us P4 pulse
# still ends inside the window for every target.
TD_PULSES = {
    "lfm": [],
    "barker13": [
        "models.waveform.params={family: barker13, chip_duration: 1.5e-08, support_origin: 0}"
    ],
    "p4-101": [
        "models.waveform.params={family: polyphase, code: p4, chip_count: 101,"
        " chip_duration: 1.5e-08, support_origin: 0}"
    ],
}


@pytest.mark.parametrize("pulse", list(TD_PULSES))
@pytest.mark.parametrize("moving", [False, True], ids=["at-rest", "moving"])
def test_large_td_batch_matches_sum_of_direct_batches(run_pipeline, pulse, moving):
    """TD signal of 1100 targets (recurrence) equals targets 0..549 plus 550..1099 (direct).

    A fast-time batch sums by recurrence from 64 carriers (kTdRecurrenceCarriers)
    when the stage has scratch, so the halves run without the memory plan,
    which keeps the direct sum. The bound is the FD test's: three c64 roundings
    and RECURRENCE_ALLOWANCE of sum_j A_j at that pulse. Every target's echo
    lies inside the window, so every tile edge, chip edge and pulse edge is
    crossed.
    """
    overrides = [
        o for o in scene_overrides(1.0) if not o.startswith("models.scene.params.targets=")
    ]
    overrides += [
        "execution.work_limits.max_carriers=1048576",
        "execution.work_limits.max_paths=1048576000",
    ]
    overrides += TD_PULSES[pulse]
    if moving:
        overrides.append(TD_MOTION)
    half = MANY_TARGETS // 2
    tag = f"{pulse}-{'moving' if moving else 'rest'}"
    whole, first, second = (
        np.stack(
            run_pipeline(
                many_target_config(name, begin, count, TD, moving, planned), name, overrides
            ).blocks("signal-data.c64le")
        ).astype(np.complex128)
        for name, begin, count, planned in (
            (f"sar-td-many-{tag}-all", 0, MANY_TARGETS, True),
            (f"sar-td-many-{tag}-first", 0, half, False),
            (f"sar-td-many-{tag}-second", half, MANY_TARGETS - half, False),
        )
    )
    samples = load_models(TD)["timing"]["params"]["sample_count"]
    whole, first, second = (v.reshape(-1, samples) for v in (whole, first, second))
    assert np.count_nonzero(np.abs(whole) > 0) > 0.1 * whole.size  # Barker-13 fills 15%
    sums = amplitude_sums_sqrt_w(load_models(TD))[:, None]
    bound = 1.01 * (2.0**-23 * (np.abs(first) + np.abs(second)) + RECURRENCE_ALLOWANCE * sums)
    error = np.abs(whole - (first + second))
    print(f"max error / bound {np.max(error / bound):.3e}")
    assert np.all(error <= bound)


# A fast-time batch below kLargeBatchCarriers sums by recurrence from 64
# carriers (kTdRecurrenceCarriers), with only the carrier groups it fills
# (td_recurrence_groups: 2 for 200 carriers).
SMALL_TD_TARGETS = 200


@pytest.mark.parametrize("pulse", list(TD_PULSES))
def test_small_td_batch_recurrence_matches_direct(run_pipeline, pulse):
    """TD signal of 200 targets: planned (recurrence) equals unplanned (direct sum).

    The bound is the large-batch test's with one c64 rounding on each side;
    sum_j A_j over all 1100 targets bounds the 200 targets' sum.
    """
    overrides = [
        o for o in scene_overrides(1.0) if not o.startswith("models.scene.params.targets=")
    ]
    overrides += [
        "execution.work_limits.max_carriers=1048576",
        "execution.work_limits.max_paths=1048576000",
    ]
    overrides += TD_PULSES[pulse]
    recurrence, direct = (
        np.stack(
            run_pipeline(
                many_target_config(name, 0, SMALL_TD_TARGETS, TD, False, planned),
                name,
                overrides,
            ).blocks("signal-data.c64le")
        ).astype(np.complex128)
        for name, planned in (
            (f"sar-td-small-{pulse}-planned", True),
            (f"sar-td-small-{pulse}-unplanned", False),
        )
    )
    samples = load_models(TD)["timing"]["params"]["sample_count"]
    recurrence, direct = (v.reshape(-1, samples) for v in (recurrence, direct))
    assert np.count_nonzero(np.abs(direct) > 0) > 0.05 * direct.size  # Barker-13 fills 9%
    sums = amplitude_sums_sqrt_w(load_models(TD))[:, None]
    bound = 1.01 * (2.0**-23 * np.abs(direct) + RECURRENCE_ALLOWANCE * sums)
    error = np.abs(recurrence - direct)
    print(f"max error / bound {np.max(error / bound):.3e}")
    assert np.all(error <= bound)
