# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a pulse-Doppler land-clutter example and write its metrics and figures.

Examples (scenario files in this directory):

- ``surveillance``: a stationary X-band radar over K clutter in a 10 m/s wind
  (surveillance-pd.yaml). Clutter-to-noise ratio against the radar-equation
  integral, the internal-motion Doppler spectrum against Billingsley's, and the
  clutter left after two- and three-pulse MTI cancellers.
- ``airborne``: an airborne look-down radar over Weibull farmland
  (airborne-pd.yaml). The clutter ridge in angle-Doppler and the mainlobe and
  sidelobe clutter across Doppler.

Usage, from the repository root inside the development container::

    python examples/simulation/scenarios/land-clutter/pulse-doppler/ground_clutter.py surveillance \\
        --sdk SDK_PREFIX --run RUN_NAME

The scenario runs through ``SDK_PREFIX/bin/curf-run`` with every installed
plugin (``libcurf_land_clutter_plugin.so`` included) into
``data/output/RUN_NAME/`` beneath this directory, which then holds the raw,
incident and detection outputs, ``metrics.json`` and the SVG figures. With
``--analyze-only`` an existing run directory is analyzed again.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.signal.windows import chebwin

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "common/pipeline"))
import curf_pipeline as pipeline  # noqa: E402
import svg_figure as svg  # noqa: E402

C = 299792458.0
BOLTZMANN = 1.380649e-23
SCENARIOS = {"surveillance": HERE / "surveillance-pd.yaml", "airborne": HERE / "airborne-pd.yaml"}


def scenario(name):
    """The parsed scenario document of an example."""
    return pipeline.load_yaml(SCENARIOS[name])


def signal(out, writer):
    """A signal writer's block 0 as [channel, pulse, sample] complex128, and its header."""
    return pipeline.signal_block(out / writer)


def detection_map(out):
    """The detection writer's range-Doppler power [doppler, range], detections and axes."""
    block = pipeline.detection_block(out / "detections")
    return block["power"], block["detections"], block["axes"]


def annulus_patches(region, spacing_m):
    """Patch centers (x, y) of an annulus region on its square lattice.

    The lattice and patch-center membership rule:
    centers ((i + 1/2) d, (j + 1/2) d) whose center lies in the ring and sector.
    """
    annulus = region["shape"]["annulus"]
    (cx, cy), (rmin, rmax) = annulus["center_m"], annulus["range_m"]
    az_min, az_max = annulus.get("azimuth_deg", [-180, 180])
    i = np.arange(math.floor((cx - rmax) / spacing_m) - 2, math.ceil((cx + rmax) / spacing_m) + 3)
    j = np.arange(math.floor((cy - rmax) / spacing_m) - 2, math.ceil((cy + rmax) / spacing_m) + 3)
    jj, ii = np.meshgrid(j, i, indexing="ij")
    x = (ii.astype(float) + 0.5) * spacing_m
    y = (jj.astype(float) + 0.5) * spacing_m
    dx, dy = x - cx, y - cy
    squared = dx * dx + dy * dy
    inside = (squared >= rmin * rmin) & (squared <= rmax * rmax)
    if az_max - az_min < 360:
        relative = np.mod(np.degrees(np.arctan2(dy, dx)) - az_min, 360.0)
        inside &= relative <= az_max - az_min
    return x[inside], y[inside]


def expected_clutter_power(doc):
    """Radar-equation clutter power per fast-time sample, E(n), and the patch count.

    For the surveillance scenario (one constant-gamma region, isotropic gains,
    static radar, LFM of unit envelope on [0, duration)): E(n) is the sum over
    patches of Pt G^2 lambda^2 sigma0(psi) A / ((4 pi)^3 R^4) for every patch
    whose echo covers sample time t_n.
    """
    radar = doc["radar"]
    region = doc["clutter"]["regions"][0]
    bandwidth = radar["waveform"]["bandwidth"]
    duration = radar["waveform"]["duration"]
    spacing = C / (2.0 * bandwidth)
    x, y = annulus_patches(region, spacing)
    height = doc["platform"]["position_m"][2]
    ground = np.hypot(x - doc["platform"]["position_m"][0], y - doc["platform"]["position_m"][1])
    slant = np.hypot(ground, height)
    grazing = np.arctan2(height, ground)
    wavelength = C / radar["carrier_hz"]
    gain = radar["antenna"]["power_gain"]
    sigma0 = 10 ** (region["terrain"]["gamma_db"] / 10) * np.sin(grazing)
    power = (
        radar["peak_power_w"]
        * gain
        * gain
        * wavelength**2
        * sigma0
        * spacing**2
        / ((4 * np.pi) ** 3 * slant**4)
    )
    step = 1.0 / radar["sample_rate_hz"]
    samples = radar["samples"]
    delay = 2.0 * slant / C - radar.get("sample_delay_s", 0.0)
    first = np.clip(np.ceil(delay / step).astype(int), 0, samples)
    last = np.clip(np.ceil((delay + duration) / step).astype(int), 0, samples)
    edges = np.zeros(samples + 1)
    np.add.at(edges, first, power)
    np.add.at(edges, last, -power)
    expected = np.cumsum(edges)[:samples]
    # Floating-point cancellation can leave positive residue after the final
    # echo (or within gaps). Count coverage exactly so those bins stay unlit.
    coverage_edges = np.zeros(samples + 1, dtype=np.int64)
    np.add.at(coverage_edges, first, 1)
    np.add.at(coverage_edges, last, -1)
    expected[np.cumsum(coverage_edges)[:samples] == 0] = 0.0
    return expected, x.size


def billingsley(wind_mps, carrier_hz):
    """Billingsley DC fraction r / (1 + r) and the Laplace rate in Doppler (s)."""
    wind_mph = wind_mps / 0.44704
    ratio = 489.8 * wind_mph**-1.55 * (carrier_hz / 1e9) ** -1.21
    beta = 1.0 / (0.1048 * (math.log10(wind_mph) + 0.4147))
    return ratio / (1 + ratio), beta * (C / carrier_hz) / 2


def expected_periodogram(dc_fraction, rate_s, prf_hz, pulses, oversample=64):
    """Mean Hann periodogram (bin fractions of the clutter power) of the Billingsley spectrum.

    The DC part is a line at zero Doppler; the AC part has the two-sided Laplace
    density (rate / 2) exp(-rate |f|), folded at the PRF. Each bin is the window's
    power response integrated against that spectrum on a grid `oversample` times
    finer than the bins.
    """
    count = pulses * oversample
    frequency = np.fft.fftfreq(count, 1.0 / prf_hz)
    cell = prf_hz / count
    folded = np.zeros(count)
    for fold in range(-3, 4):
        folded += 0.5 * rate_s * np.exp(-rate_s * np.abs(frequency + fold * prf_hz)) * cell
    folded = (1 - dc_fraction) * folded / folded.sum()
    folded[0] += dc_fraction
    response = np.abs(np.fft.fft(np.hanning(pulses), count)) ** 2
    spectrum = np.real(np.fft.ifft(np.fft.fft(folded) * np.fft.fft(response)))
    bins = spectrum[::oversample]
    return np.fft.fftshift(bins / bins.sum())


def canceller_attenuation(dc_fraction, rate_s, prf_hz, order):
    """Expected clutter attenuation (input over output power) of an MTI canceller.

    `order` 1 is the two-pulse (1 - z^-1), 2 the three-pulse (1 - z^-1)^2 canceller;
    |H(f)|^2 = (4 sin^2(pi f T))^order, integrated against the Laplace AC density.
    """
    frequency = np.linspace(-prf_hz / 2, prf_hz / 2, 400001)
    density = np.zeros_like(frequency)
    for fold in range(-3, 4):
        density += 0.5 * rate_s * np.exp(-rate_s * np.abs(frequency + fold * prf_hz))
    gain = (4 * np.sin(np.pi * frequency / prf_hz) ** 2) ** order
    out = (1 - dc_fraction) * np.trapezoid(gain * density, frequency)
    return 1.0 / out


def binned(values, axis_m, edges_m):
    """Mean of `values` (per sample) in range bins; NaN for an empty bin."""
    index = np.digitize(axis_m, edges_m) - 1
    result = np.full(len(edges_m) - 1, np.nan)
    for k in range(len(result)):
        chosen = index == k
        if chosen.any():
            result[k] = values[chosen].mean()
    return result


def db(value):
    """10 log10 of a power, NaN for nonpositive values."""
    value = np.asarray(value, float)
    return np.where(value > 0, 10 * np.log10(np.where(value > 0, value, 1)), np.nan)


def surveillance_metrics(out, doc):
    """CNR, Doppler spectrum and MTI metrics of example (a); writes its figures."""
    radar = doc["radar"]
    raw, header = signal(out, "raw")
    incident, _ = signal(out, "incident")
    raw, incident = raw[0], incident[0]
    pulses, samples = incident.shape
    noise_cfg = radar["receiver"]["noise"]
    noise_expected = (
        BOLTZMANN
        * noise_cfg["temperature_k"]
        * noise_cfg["noise_factor"]
        * noise_cfg["bandwidth_hz"]
    )
    noise_measured = float(np.mean(np.abs(raw - incident) ** 2))

    expected, patches = expected_clutter_power(doc)
    power = np.mean(np.abs(incident) ** 2, axis=0)
    lit = expected > 0
    ratio = power[lit] / expected[lit]
    q = float(ratio.mean())
    batches = np.array_split(ratio, 16)
    standard_error = float(np.std([b.mean() for b in batches], ddof=1) / math.sqrt(16))

    step = 1.0 / radar["sample_rate_hz"]
    range_m = C * (radar.get("sample_delay_s", 0.0) + step * np.arange(samples)) / 2
    edges = np.arange(0.0, range_m[-1] + 250.0, 250.0)
    centers = 0.5 * (edges[:-1] + edges[1:]) / 1000
    measured_cnr = db(binned(power, range_m, edges) / noise_measured)
    predicted_cnr = db(binned(expected, range_m, edges) / noise_expected)
    svg.line_chart(
        out / "cnr_vs_range.svg",
        "Clutter-to-noise ratio per sample, before pulse compression",
        "slant range (km)",
        "CNR (dB)",
        [
            ("measured (incident clutter / receiver noise)", centers, measured_cnr),
            ("radar-equation integral / kTFB", centers, predicted_cnr),
        ],
        notes=[f"q = {q:.4f} ({10 * math.log10(q):+.3f} dB)", f"{patches} patches"],
    )

    # Internal-motion Doppler spectrum over the samples with high CNR. Each
    # sample's periodogram is divided by its clutter power before averaging, so
    # far samples weigh as much as near ones: the power falls as R^-4, and an
    # unweighted mean would rest on the few nearest patches' motion phasors.
    strong = expected / noise_expected > 100.0
    window = np.hanning(pulses)[:, None]
    spectrum = np.abs(np.fft.fft(raw[:, strong] * window, axis=0)) ** 2
    # Parseval: a sample's periodogram bins sum to pulses x sum(w^2) x its power.
    scale = pulses * np.sum(window**2) * power[strong]
    measured = np.fft.fftshift(np.mean(spectrum / scale, axis=1))
    noise_share = float(np.mean(noise_measured / (pulses * power[strong])))
    doppler = np.fft.fftshift(np.fft.fftfreq(pulses, 1.0 / radar["prf_hz"]))
    region = doc["clutter"]["regions"][0]
    dc_fraction, rate = billingsley(region["wind_mps"], radar["carrier_hz"])
    model = expected_periodogram(dc_fraction, rate, radar["prf_hz"], pulses)
    svg.line_chart(
        out / "doppler_spectrum.svg",
        "Internal-motion Doppler spectrum (Hann; mean over samples with CNR > 20 dB)",
        "Doppler (Hz)",
        "power per bin / sample clutter power (dB)",
        [
            ("measured (raw IQ)", doppler, db(measured)),
            ("Billingsley expectation + noise", doppler, db(model + noise_share)),
        ],
        notes=[f"DC fraction r/(1+r) = {dc_fraction:.3f}", f"mean |f| = {1 / rate:.1f} Hz"],
    )
    zero = pulses // 2
    near = slice(zero - 1, zero + 2)

    # MTI cancellers on the clutter (incident) and on the noise.
    results = {}
    series = [("no MTI", centers, measured_cnr)]
    for order, label in ((1, "two-pulse"), (2, "three-pulse")):
        taps = np.array([1.0, -1.0]) if order == 1 else np.array([1.0, -2.0, 1.0])
        filtered = sum(t * incident[k : pulses - len(taps) + 1 + k] for k, t in enumerate(taps))
        noise_filtered = sum(
            t * (raw - incident)[k : pulses - len(taps) + 1 + k] for k, t in enumerate(taps)
        )
        clutter_out = np.mean(np.abs(filtered) ** 2, axis=0)
        noise_out = float(np.mean(np.abs(noise_filtered) ** 2))
        attenuation = float(np.sum(power[lit]) / np.sum(clutter_out[lit]))
        results[label] = {
            "clutter_attenuation_db": 10 * math.log10(attenuation),
            "expected_attenuation_db": 10
            * math.log10(canceller_attenuation(dc_fraction, rate, radar["prf_hz"], order)),
            "improvement_factor_db": 10 * math.log10(attenuation * float(np.sum(taps**2))),
            "noise_gain": noise_out / noise_measured,
        }
        series.append(
            (f"{label} canceller", centers, db(binned(clutter_out, range_m, edges) / noise_out))
        )
    svg.line_chart(
        out / "mti_residual.svg",
        "Clutter left after MTI (clutter-to-noise ratio at the canceller output)",
        "slant range (km)",
        "CNR (dB)",
        series,
    )

    rd_power, _, axes = detection_map(out)
    svg.heat_map(
        out / "range_doppler.svg",
        "Range-Doppler power after pulse compression (pipeline output)",
        "slant range (km)",
        "Doppler (Hz)",
        db(rd_power),
        _extent(axes["range_m"] / 1000, axes["doppler_hz"]),
        _limits(db(rd_power)),
        "dB",
    )
    return {
        "patches": int(patches),
        "q": q,
        "q_db": 10 * math.log10(q),
        "q_standard_error": standard_error,
        "noise_power_w": noise_measured,
        "noise_expected_w": noise_expected,
        "noise_ratio": noise_measured / noise_expected,
        "billingsley_dc_fraction": dc_fraction,
        "billingsley_mean_abs_doppler_hz": 1 / rate,
        "measured_zero_doppler_fraction": float(measured[near].sum()),
        "expected_zero_doppler_fraction": float(model[near].sum()),
        "mti": results,
        "cnr_db_at_1km": float(measured_cnr[int(1000 // 250)]),
        "cnr_db_at_4km": float(measured_cnr[int(4000 // 250)]),
        # Per 250 m bin; the innermost bins rest on few strong patches (the
        # power falls as R^-5), whose fixed texture and speckle make them scatter
        # by about 0.7 dB from seed to seed (see the README).
        "cnr_bins": [
            {
                "range_km": [float(edges[k] / 1000), float(edges[k + 1] / 1000)],
                "measured_db": None if np.isnan(measured_cnr[k]) else float(measured_cnr[k]),
                "predicted_db": None if np.isnan(predicted_cnr[k]) else float(predicted_cnr[k]),
            }
            for k in range(len(centers))
        ],
    }


def _extent(x, y):
    """Cell-edge extent of uniformly spaced centers x and y."""
    dx = x[1] - x[0] if len(x) > 1 else 1.0
    dy = y[1] - y[0] if len(y) > 1 else 1.0
    return (
        float(min(x[0], x[-1]) - abs(dx) / 2),
        float(max(x[0], x[-1]) + abs(dx) / 2),
        float(min(y[0], y[-1]) - abs(dy) / 2),
        float(max(y[0], y[-1]) + abs(dy) / 2),
    )


def _limits(values_db, span=60.0):
    """Color limits: the top `span` dB below the largest finite value."""
    top = float(np.nanmax(values_db))
    return (top - span, top)


def airborne_metrics(out, doc):
    """Clutter ridge and Doppler occupancy of example (b); writes its figures."""
    radar = doc["radar"]
    raw, _ = signal(out, "raw")
    incident, _ = signal(out, "incident")
    channels, pulses, samples = raw.shape
    wavelength = C / radar["carrier_hz"]
    speed = float(np.linalg.norm(doc["platform"]["velocity_m_s"]))
    ridge_slope = 2 * speed / wavelength
    offsets = np.array(radar["array"]["rx_offsets_body_m"])
    spacing = float(offsets[1, 0] - offsets[0, 0])

    # Angle-Doppler power of the clutter, averaged over every range sample. The
    # ridge fit takes the angle of peak power in each Doppler bin, weighted by
    # that power, outside the mainlobe clutter (the eight-element angle response
    # there is dominated by the strong broadside clutter) and inside the
    # sidelobe clutter edge.
    angle_bins = 256
    window = np.hanning(pulses)[None, :, None] * np.hanning(channels + 2)[1:-1, None, None]
    cube = np.fft.fft(np.fft.fft(incident * window, angle_bins, axis=0), axis=1)
    angle_doppler = np.fft.fftshift(np.mean(np.abs(cube) ** 2, axis=2))
    u = np.fft.fftshift(np.fft.fftfreq(angle_bins)) * wavelength / spacing
    doppler = np.fft.fftshift(np.fft.fftfreq(pulses, 1.0 / radar["prf_hz"]))
    peak_u = u[np.argmax(angle_doppler, axis=0)]
    weights = angle_doppler.max(axis=0)
    fit = (np.abs(doppler) > 0.25 * ridge_slope) & (np.abs(doppler) < 0.95 * ridge_slope)
    # Power-weighted least squares for f_D = slope u through the origin.
    slope = float(
        np.sum(weights[fit] * peak_u[fit] * doppler[fit]) / np.sum(weights[fit] * peak_u[fit] ** 2)
    )
    visible = np.abs(u) <= 1
    ad_db = db(angle_doppler[visible] / angle_doppler.max())
    svg.heat_map(
        out / "angle_doppler.svg",
        "Clutter ridge: angle-Doppler power (8-element array, 64 pulses, clutter only)",
        "Doppler (kHz)",
        "spatial frequency u = cos(cone angle from velocity)",
        ad_db,
        _extent(doppler / 1000, u[visible]),
        (-60.0, 0.0),
        "dB",
        lines=[
            (
                f"f_D = (2 v / lambda) u, slope {ridge_slope / 1000:.2f} kHz",
                ridge_slope * np.array([-1.0, 1.0]) / 1000,
                np.array([-1.0, 1.0]),
            )
        ],
    )

    # Pipeline range-Doppler map (beam on boresight): mainlobe and sidelobe clutter.
    rd_power, _, axes = detection_map(out)
    rd_db = db(rd_power)
    svg.heat_map(
        out / "range_doppler.svg",
        "Range-Doppler power, beam on boresight (pipeline output; range folds at 7.5 km)",
        "ambiguous slant range (km)",
        "Doppler (kHz)",
        rd_db,
        _extent(axes["range_m"] / 1000, axes["doppler_hz"] / 1000),
        _limits(rd_db, 70.0),
        "dB",
    )
    profile = rd_power.mean(axis=1)
    # The same beam (equal weights: boresight is broadside to the array) on the
    # clutter alone, with a 100 dB Chebyshev slow-time window so the mainlobe
    # clutter's window leakage (Hamming: -43 dB) does not hide the sidelobe clutter.
    beam = incident.sum(axis=0) * chebwin(pulses, at=100)[:, None]
    clean = np.fft.fftshift(np.mean(np.abs(np.fft.fft(beam, axis=0)) ** 2, axis=1))
    noise_floor = float(np.median(profile[np.abs(axes["doppler_hz"]) > ridge_slope]))
    clutter_raw = np.mean(np.abs(incident) ** 2)
    noise_raw = np.mean(np.abs(raw - incident) ** 2)
    svg.line_chart(
        out / "doppler_profile.svg",
        "Clutter across Doppler, beam on boresight (mean over range)",
        "Doppler (kHz)",
        "power (dB relative to the mainlobe peak)",
        [
            (
                "pipeline range-Doppler map (with noise)",
                axes["doppler_hz"] / 1000,
                db(profile / profile.max()),
            ),
            (
                "clutter only (incident, 100 dB Chebyshev window)",
                doppler / 1000,
                db(clean / clean.max()),
            ),
        ],
        ylim=(-110.0, 15.0),
        notes=[f"sidelobe clutter edge 2 v / lambda = {ridge_slope / 1000:.2f} kHz"],
    )
    sidelobe = (np.abs(doppler) > 2500) & (np.abs(doppler) < 0.9 * ridge_slope)
    return {
        "ridge_slope_hz": slope,
        "expected_ridge_slope_hz": ridge_slope,
        "ridge_slope_ratio": slope / ridge_slope,
        "mainlobe_peak_doppler_hz": float(axes["doppler_hz"][np.argmax(profile)]),
        "sidelobe_clutter_level_db": float(10 * np.log10(clean[sidelobe].mean() / clean.max())),
        "pipeline_beyond_ridge_level_db": float(10 * np.log10(noise_floor / profile.max())),
        "clutter_to_noise_db": float(10 * np.log10(clutter_raw / noise_raw)),
        "clutter_beyond_ridge_level_db": float(
            10 * np.log10(clean[np.abs(doppler) > ridge_slope].mean() / clean.max())
        ),
        "channels": channels,
        "pulses": pulses,
        "samples": samples,
    }


def main():
    """Run (unless --analyze-only) and analyze one example; print its metrics."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("example", choices=sorted(SCENARIOS))
    args, out = pipeline.example_arguments(parser, HERE)
    if not args.analyze_only:
        pipeline.run_example(args.sdk, SCENARIOS[args.example], out, args.example)
    doc = scenario(args.example)
    metrics = (surveillance_metrics if args.example == "surveillance" else airborne_metrics)(
        out, doc
    )
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
