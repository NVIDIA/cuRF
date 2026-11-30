# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Doppler windows and the range taper, against SciPy's FP64 windows.

Modes:

- ``weights``: for every family (custom with seeded coefficients of mixed sign), N in
  {1, 2, 13, 64, 1000, 4096} and the default plus one
  non-default parameter set, the range-Doppler core's f32 window and the compression core's
  tapered filter (read back by the weights tool, which checks conj(tx[N-1-i]) w[N-1-i] for a
  complex non-palindromic reference) match SciPy within 1e-6 absolute, and each
  record's coherent gain sum(w)/N and ENBW N sum(w^2)/sum(w)^2 match those formulas on the
  SciPy weights within 1e-9 relative (an ENBW is null when the weights sum to zero).
- ``endtoend``: a 1000-pulse CPI in blocks of 64 with a Taylor Doppler window matches the
  FP64 reference pipeline within relative L2 1e-5, with targets in their bins; a Hann range
  taper (rectangular Doppler window, 256 pulses in blocks of 64) gives compressed range
  profiles, recovered from the map by the inverse Doppler FFT, that match the FP64 tapered
  matched filter within relative L2 1e-5. A blackman Doppler window with a custom range
  taper, and a custom Doppler window with a blackman range taper, match the FP64 pipeline
  within relative L2 1e-5. frames.jsonl carries both records. Explicit
  defaults (Hamming, none) give maps and rows byte-identical to a run that sets nothing.
- ``errors``: an unknown family, a field of another family, sidelobe_db <= 0, nbar < 1 and
  beta < 0 are refused at configuration, for both stages, as are nbar > 1000 and beta > 700
  (bounds that keep setup finite and fast), custom coefficients of the wrong length (the
  message names the key and the length), all zero or absent, and a window set both at the
  scenario's processing level and in its stage map.
- ``fmcw``: the FMCW range and Doppler FFTs take the same windows. For every family, a
  generated FMCW scenario (one channel, 8 chirps of 64 samples) gives a map that matches
  the FP64 range and Doppler FFTs of its raw IQ, windowed by the range-Doppler core's f32
  weights for the same family and length, within relative L2 1e-5; frames.jsonl carries
  range_taper and doppler_window records equal, value for value, to the PD cores' records
  for the same family and length, and within 1e-9 of SciPy's gains. Wrong-length, all-zero
  and old-form windows are refused at configuration.

Runs write beneath the pulse-Doppler point-target example's data/output and are deleted on success.

Usage: check_windows.py SDK_PREFIX REPOSITORY_ROOT MODE [WEIGHTS_TOOL]
(WEIGHTS_TOOL for weights and fmcw)
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.signal import windows as sw

# Reuse the cpi_blocks scenario, runner and reference helpers without leaving bytecode behind.
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpi_blocks"))
import check_cpi as cpi  # noqa: E402

check = cpi.check
SIZES = (1, 2, 13, 64, 1000, 4096)
# (family, nbar, sidelobe_db, beta) parameter sets: the defaults, then one other.
FAMILIES = {
    "none": [(0, 0.0, 0.0)],
    "rectangular": [(0, 0.0, 0.0)],
    "hann": [(0, 0.0, 0.0)],
    "hamming": [(0, 0.0, 0.0)],
    "blackman": [(0, 0.0, 0.0)],
    "blackman_harris": [(0, 0.0, 0.0)],
    "taylor": [(4, 35.0, 0.0), (6, 45.0, 0.0)],
    "chebyshev": [(0, 60.0, 0.0), (0, 80.0, 0.0)],
    "kaiser": [(0, 0.0, 6.0), (0, 0.0, 2.5)],
    "custom": [(0, 0.0, 0.0)],
}


def custom_coefficients(n):
    """Seeded coefficients of mixed sign with a positive mean: a custom window over n."""
    return np.random.default_rng(n).uniform(-0.5, 1.5, n)


def case_line(kind, family, nbar, sidelobe_db, beta, n):
    """One weights-tool case; custom appends its coefficients."""
    fields = [kind, family, nbar, sidelobe_db, beta, n]
    if family == "custom":
        fields += [repr(float(v)) for v in custom_coefficients(n)]
    return " ".join(str(v) for v in fields) + "\n"


def reference(family, n, nbar=4, sidelobe_db=35.0, beta=6.0):
    """SciPy's symmetric FP64 window, or a custom window's coefficients."""
    if family == "custom":
        return custom_coefficients(n)
    if family in ("none", "rectangular"):
        return np.ones(n)
    if family == "taylor":
        return sw.taylor(n, nbar, sidelobe_db, norm=True, sym=True)
    if family == "chebyshev":
        return sw.chebwin(n, sidelobe_db, sym=True)
    if family == "kaiser":
        return sw.kaiser(n, beta, sym=True)
    name = {
        "hann": "hann",
        "hamming": "hamming",
        "blackman": "blackman",
        "blackman_harris": "blackmanharris",
    }[family]
    # Keep SciPy's floating-point endpoints, matching the imported generator.
    # Clipping Blackman used to change the N=2 coherent gain and ENBW contract.
    return getattr(sw, name)(n, sym=True)


def gains(w):
    """FP64 coherent gain and ENBW in bins; ENBW is None when the weights sum to zero."""
    total = float(np.sum(w))
    return total / len(w), (len(w) * float(np.sum(w * w)) / total**2 if total else None)


def relative(a, b):
    """|a - b| / |b|, or |a - b| when b is zero."""
    return abs(a - b) / abs(b) if b else abs(a - b)


def check_record(record, family, w, label, nbar=0, sidelobe_db=0.0, beta=0.0):
    """A window record names its family and parameters, with gains within 1e-9 relative."""
    check(record is not None and record["family"] == family, f"{label}: record {record}")
    expected = {"taylor": ("nbar", "sidelobe_db"), "chebyshev": ("sidelobe_db",)}
    expected = expected.get(family, ("beta",) if family == "kaiser" else ())
    values = {"nbar": nbar, "sidelobe_db": sidelobe_db, "beta": beta}
    for key in ("nbar", "sidelobe_db", "beta"):
        if key in expected:
            check(record.get(key) == values[key], f"{label}: {key} {record.get(key)}")
        else:
            check(record.get(key, 0) == 0, f"{label}: unexpected {key} {record.get(key)}")
    coherent, enbw = gains(w)
    errors = [relative(record["coherent_gain"], coherent)]
    if enbw is None:
        check(record["enbw_bins"] is None, f"{label}: ENBW {record['enbw_bins']}, expected null")
    else:
        errors.append(relative(record["enbw_bins"], enbw))
    check(max(errors) <= 1e-9, f"{label}: gain relative error {max(errors):.3e} exceeds 1e-9")
    return max(errors)


def weights(runner, tool):
    """The cores' device weights and records against SciPy."""
    cases = []
    for family, sets in FAMILIES.items():
        for nbar, sidelobe_db, beta in sets:
            for n in SIZES:
                kinds = ("taper",) if family == "none" else ("doppler", "taper")
                cases += [(kind, family, nbar, sidelobe_db, beta, n) for kind in kinds]
    stdin = "".join(case_line(*case) for case in cases)
    result = subprocess.run([tool], input=stdin, capture_output=True, text=True, timeout=1800)
    check(result.returncode == 0, f"weights tool exit {result.returncode}\n{result.stderr}")
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    check(len(rows) == len(cases), f"{len(rows)} tool rows for {len(cases)} cases")
    worst_weight = worst_gain = 0.0
    for (kind, family, nbar, sidelobe_db, beta, n), row in zip(cases, rows, strict=True):
        label = f"{kind} {family} nbar={nbar} sll={sidelobe_db} beta={beta} N={n}"
        check("error" not in row, f"{label}: refused: {row.get('error')}")
        w = reference(family, n, nbar, sidelobe_db, beta)
        error = float(np.max(np.abs(np.array(row["weights"]) - w)))
        check(error <= 1e-6, f"{label}: weight error {error:.3e} exceeds 1e-6")
        gain = check_record(row["record"], family, w, label, nbar, sidelobe_db, beta)
        worst_weight, worst_gain = max(worst_weight, error), max(worst_gain, gain)
    print(
        f"weights: {len(cases)} cases, worst weight error {worst_weight:.3e}, "
        f"worst gain relative error {worst_gain:.3e}",
        flush=True,
    )
    # Setup cost of the O(N^2) Chebyshev window at the longest benchmarked CPI.
    timing = subprocess.run(
        [tool], input="doppler chebyshev 0 60 0 65536\n", capture_output=True, text=True
    )
    check(timing.returncode == 0, f"timing run exit {timing.returncode}\n{timing.stderr}")
    plan_ms = json.loads(timing.stdout)["plan_ms"]
    print(f"weights: Chebyshev plan for 65536 pulses took {plan_ms:.0f} ms", flush=True)


def windowed_run(runner, name, pulses, block, processing):
    """Run the cpi_blocks scenario with `processing` window settings; return its output dir."""
    out = runner.work / name
    document = cpi.scenario(pulses, block, out)
    if processing:
        document["processing"] = processing
    config = runner.work / f"{name}.yaml"
    config.write_text(json.dumps(document))
    code, stderr = runner.run(config, name)
    check(code == 0, f"{name}: curf-run exit {code}\n{stderr[-2000:]}")
    return out


def map_of(out, record):
    """The written complex map [Doppler, range]."""
    data = out / "detections" / record["files"]["rdmap"]["file"]
    return np.fromfile(data, np.complex64).reshape(record["shape"][1:]).astype(np.complex128)


def compressed(raw, taper):
    """FP64 compression with the tapered reference: conj-reversed, FFT, scale and crop."""
    pulses, samples = raw.shape
    taps = len(cpi.BARKER13)
    fft_length = cpi.next_pow2(max(taps, samples))
    matched = np.fft.fft(np.conj((cpi.BARKER13 * taper)[::-1]), fft_length)
    profile = np.fft.ifft(np.fft.fft(raw, fft_length, axis=1) * matched, axis=1)
    return profile[:, taps - 1 : samples] * cpi.COMPRESSION_SCALE


def doppler(profiles, window):
    """FP64 Doppler processing: window, zero-padded FFT, fftshift and center crop."""
    pulses = profiles.shape[0]
    length = cpi.next_pow2(pulses)
    spectrum = np.fft.fftshift(np.fft.fft(profiles * window[:, None], length, axis=0), axes=0)
    begin = (length - pulses) // 2
    return spectrum[begin : begin + pulses]


def rel_l2(actual, expected):
    """Relative L2 error of `actual` against `expected`."""
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def endtoend(runner):
    """Taylor Doppler window and Hann range taper against FP64; explicit defaults identical."""
    # Taylor Doppler window over a multi-block CPI that ends on a shorter block.
    pulses, block, nbar, sidelobe_db = 1000, 64, 5, 40.0
    window = {"family": "taylor", "nbar": nbar, "sidelobe_db": sidelobe_db}
    out = windowed_run(runner, "taylor", pulses, block, {"doppler_window": window})
    record = cpi.map_record(out, pulses, block)
    taylor = sw.taylor(pulses, nbar, sidelobe_db, norm=True, sym=True)
    raw = cpi.raw_iq(out)[0]
    rdmap = map_of(out, record)
    error = rel_l2(rdmap, doppler(compressed(raw, np.ones(13)), taylor))
    print(f"endtoend: Taylor Doppler window, {pulses} pulses: rel L2 {error:.3e}", flush=True)
    check(error <= 1e-5, f"Taylor map relative L2 {error:.3e} exceeds 1e-5")
    cpi.check_peaks(rdmap, record, pulses, "taylor")
    gain = check_record(record["doppler_window"], "taylor", taylor, "Taylor", nbar, sidelobe_db)
    gain = max(gain, check_record(record["range_taper"], "none", np.ones(13), "taper none"))
    print(f"endtoend: Taylor records, worst gain relative error {gain:.3e}", flush=True)
    shutil.rmtree(out)

    # Hann range taper. A rectangular window over a power-of-two CPI keeps the Doppler FFT
    # invertible, so the inverse FFT of the map recovers each pulse's compressed profile.
    pulses, block = 256, 64
    settings = {"range_taper": {"family": "hann"}, "doppler_window": {"family": "rectangular"}}
    out = windowed_run(runner, "hann", pulses, block, settings)
    record = cpi.map_record(out, pulses, block)
    hann = sw.hann(13, sym=True)
    expected = compressed(cpi.raw_iq(out)[0], hann)
    rdmap = map_of(out, record)
    profiles = np.fft.ifft(np.fft.ifftshift(rdmap, axes=0), axis=0)
    error = rel_l2(profiles, expected)
    map_error = rel_l2(rdmap, doppler(expected, np.ones(pulses)))
    print(
        f"endtoend: Hann range taper, compressed profiles rel L2 {error:.3e}, "
        f"map rel L2 {map_error:.3e}",
        flush=True,
    )
    check(error <= 1e-5, f"Hann profile relative L2 {error:.3e} exceeds 1e-5")
    check(map_error <= 1e-5, f"Hann map relative L2 {map_error:.3e} exceeds 1e-5")
    # The untapered filter's profiles are clearly different: the taper took effect.
    untapered = rel_l2(compressed(cpi.raw_iq(out)[0], np.ones(13)), expected)
    check(untapered > 1e-2, f"untapered profiles differ by only {untapered:.3e}")
    gain = check_record(record["range_taper"], "hann", hann, "Hann taper")
    gain = max(gain, check_record(record["doppler_window"], "rectangular", np.ones(pulses), "rect"))
    print(f"endtoend: Hann records, worst gain relative error {gain:.3e}", flush=True)
    shutil.rmtree(out)

    # blackman and custom on each axis: the map matches the FP64 pipeline with those weights.
    taps = len(cpi.BARKER13)
    for doppler_family, taper_family in (("blackman", "custom"), ("custom", "blackman")):
        settings, weights = {}, {}
        for key, family, n in (
            ("doppler_window", doppler_family, pulses),
            ("range_taper", taper_family, taps),
        ):
            weights[key] = reference(family, n)
            settings[key] = {"family": family}
            if family == "custom":
                settings[key]["coefficients"] = [float(v) for v in weights[key]]
        name = f"{doppler_family}-{taper_family}"
        out = windowed_run(runner, name, pulses, block, settings)
        record = cpi.map_record(out, pulses, block)
        expected = doppler(
            compressed(cpi.raw_iq(out)[0], weights["range_taper"]), weights["doppler_window"]
        )
        error = rel_l2(map_of(out, record), expected)
        print(
            f"endtoend: {doppler_family} Doppler window, {taper_family} range taper: "
            f"map rel L2 {error:.3e}",
            flush=True,
        )
        check(error <= 1e-5, f"{name} map relative L2 {error:.3e} exceeds 1e-5")
        gain = check_record(
            record["doppler_window"], doppler_family, weights["doppler_window"], name
        )
        gain = max(
            gain, check_record(record["range_taper"], taper_family, weights["range_taper"], name)
        )
        print(f"endtoend: {name} records, worst gain relative error {gain:.3e}", flush=True)
        shutil.rmtree(out)

    # Explicit defaults: the same bytes as a run that sets nothing, frames.jsonl included.
    plain = windowed_run(runner, "default", pulses, block, None)
    explicit = windowed_run(
        runner,
        "explicit",
        pulses,
        block,
        {"doppler_window": {"family": "hamming"}, "range_taper": {"family": "none"}},
    )
    names = sorted(p.name for p in (plain / "detections").iterdir())
    check(names, "default run wrote no detections")
    for name in names:
        a = (plain / "detections" / name).read_bytes()
        b = (explicit / "detections" / name).read_bytes()
        check(a == b, f"explicit defaults: {name} differs")
    print(f"endtoend: explicit defaults byte-identical ({len(names)} files)", flush=True)
    shutil.rmtree(plain)
    shutil.rmtree(explicit)


def errors(runner):
    """Invalid windows are refused at configuration, with their reason."""
    # The composer checks each stage's params against its schema (with the path);
    # sidelobe_db > 0 is the stages' own check at configuration.
    cases = (
        ("doppler_window", {"family": "gaussian"}, "doppler_window.family: unknown union tag"),
        ("doppler_window", {"family": "none"}, "doppler_window.family: unknown union tag"),
        ("doppler_window", {"family": "hann", "beta": 3}, "doppler_window.beta: unknown YAML key"),
        ("doppler_window", {"family": "chebyshev", "nbar": 4}, "doppler_window.nbar: unknown YAML"),
        (
            "doppler_window",
            {"family": "taylor", "sidelobe_db": 0},
            "doppler_window.sidelobe_db: value must be greater than the minimum",
        ),
        (
            "doppler_window",
            {"family": "chebyshev", "sidelobe_db": -20},
            "doppler_window.sidelobe_db: value below minimum",
        ),
        ("doppler_window", {"family": "taylor", "nbar": 0}, "doppler_window.nbar: value below"),
        ("doppler_window", {"family": "kaiser", "beta": -1}, "doppler_window.beta: value below"),
        ("doppler_window", {"family": "kaiser", "beta": 701}, "doppler_window.beta: value above"),
        ("doppler_window", {"family": "taylor", "nbar": 1001}, "doppler_window.nbar: value above"),
        ("range_taper", {"family": "gaussian"}, "range_taper.family: unknown union tag"),
        ("range_taper", {"family": "kaiser", "sidelobe_db": 3}, "range_taper.sidelobe_db: unknown"),
        (
            "range_taper",
            {"family": "taylor", "sidelobe_db": 0},
            "range_taper.sidelobe_db: value must be greater than the minimum",
        ),
        ("range_taper", {"family": "taylor", "nbar": 0}, "range_taper.nbar: value below minimum"),
        ("range_taper", {"family": "kaiser", "beta": -0.5}, "range_taper.beta: value below"),
        ("range_taper", {"family": "kaiser", "beta": 1e4}, "range_taper.beta: value above"),
        ("range_taper", {"family": "taylor", "nbar": 1000000}, "range_taper.nbar: value above"),
        (
            "doppler_window",
            {"family": "custom", "coefficients": [1.0] * 63},
            "PD range-Doppler doppler_window (one coefficient per CPI pulse): "
            "the custom window has 63 coefficients; it needs 64",
        ),
        (
            "range_taper",
            {"family": "custom", "coefficients": [1.0] * 12},
            "PD compression range_taper (one coefficient per waveform sample): "
            "the custom window has 12 coefficients; it needs 13",
        ),
        ("doppler_window", {"family": "custom", "coefficients": [0] * 64}, "are all zero"),
        ("range_taper", {"family": "custom", "coefficients": [0.0] * 13}, "are all zero"),
        ("doppler_window", {"family": "custom"}, "doppler_window.coefficients: "),
        ("range_taper", {"family": "custom", "coefficients": []}, "range_taper.coefficients: "),
        (
            "doppler_window",
            {"family": "hann", "coefficients": [1.0] * 64},
            "doppler_window.coefficients: unknown YAML key",
        ),
    )
    for index, (key, value, message) in enumerate(cases):
        name = f"err-{index}"
        document = cpi.scenario(64, 64, runner.work / name)
        document["processing"] = {key: value}
        config = runner.work / f"{name}.yaml"
        config.write_text(json.dumps(document))
        code, stderr = runner.run(config, name)
        check(code != 0, f"{key} {value}: accepted")
        check(message in stderr, f"{key} {value}: unexpected failure\n{stderr[-2000:]}")
        check(
            not (runner.work / name / "detections").exists(),
            f"{key} {value}: the run started before refusing",
        )
        reason = next((line for line in stderr.splitlines() if message in line), message)
        print(f"errors: {key} {value} refused: {reason.strip()}", flush=True)

    # A window set both at the processing level and in its stage map.
    name = "err-twice"
    document = cpi.scenario(64, 64, runner.work / name)
    document["processing"] = {
        "doppler_window": {"family": "hann"},
        "doppler": {"doppler_window": {"family": "hann"}},
    }
    config = runner.work / f"{name}.yaml"
    config.write_text(json.dumps(document))
    code, stderr = runner.run(config, name)
    check(code != 0 and "also set in processing.doppler" in stderr, f"twice: {stderr[-2000:]}")
    print("errors: doppler_window set twice refused", flush=True)


# FMCW: one channel, 8 chirps of 64 samples, one moving target in range.
FMCW_CHIRPS, FMCW_SAMPLES = 8, 64
# Non-default parameters for the families that take them.
FMCW_PARAMETERS = {
    "taylor": {"nbar": 6, "sidelobe_db": 45.0},
    "chebyshev": {"sidelobe_db": 80.0},
    "kaiser": {"beta": 2.5},
}


def fmcw_scenario(out_dir, processing):
    """A one-channel FMCW scenario (the FMCW point-target radar without its array)."""
    return {
        "curf": {"scenario": 1},
        "mode": "fmcw",
        "epoch_gps_ns": 1400000000000000000,
        "scene": {
            "targets": [
                {
                    "id": 1,
                    "position_m": [21.3, 4.0, 0.0],
                    "velocity_m_s": [-4.0, 0.0, 0.0],
                    "rcs_sqm": 5.0,
                    "fluctuation": "swerling_0",
                }
            ]
        },
        "platform": {"position_m": [0.0, 0.0, 0.0]},
        "radar": {
            "collection_id": 7,
            "carrier_hz": 77.0e9,
            "pulses": FMCW_CHIRPS,
            "prf_hz": 20000,
            "samples": FMCW_SAMPLES,
            "sample_rate_hz": 4.0e6,
            "sample_delay_s": 1.0e-6,
            "ramp": {"duration_s": 2.0e-5, "slope_hz_per_s": 3.0e12},
            "tx_antenna": {"power_gain": 16.0},
            "rx_antenna": {"power_gain": 9.0},
        },
        "processing": processing,
        "output": {"dir": str(out_dir)},
    }


def fmcw_window(family, n):
    """The window param for a family over n samples."""
    window = {"family": family, **FMCW_PARAMETERS.get(family, {})}
    if family == "custom":
        window["coefficients"] = [float(v) for v in custom_coefficients(n)]
    return window


def pd_cores(tool, families):
    """The PD cores' f32 windows and records over the FMCW lengths, keyed (kind, family, n)."""
    cases = []
    for family in families:
        p = FMCW_PARAMETERS.get(family, {})
        parameters = (p.get("nbar", 0), p.get("sidelobe_db", 0.0), p.get("beta", 0.0))
        lengths = (("doppler", FMCW_CHIRPS), ("doppler", FMCW_SAMPLES), ("taper", FMCW_SAMPLES))
        for kind, n in lengths:
            cases.append((kind, family, *parameters, n))
    stdin = "".join(case_line(*case) for case in cases)
    result = subprocess.run([tool], input=stdin, capture_output=True, text=True, timeout=600)
    check(result.returncode == 0, f"weights tool exit {result.returncode}\n{result.stderr}")
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    check(len(rows) == len(cases), f"{len(rows)} tool rows for {len(cases)} cases")
    for case, row in zip(cases, rows, strict=True):
        check("error" not in row, f"{case}: refused: {row.get('error')}")
    return {(c[0], c[1], c[5]): row for c, row in zip(cases, rows, strict=True)}


def same_record(written, core, label):
    """A written window record equals the PD core's record for the same family and length."""
    check(written is not None, f"{label}: record is null")
    for key in ("family", "coherent_gain", "enbw_bins"):
        check(written[key] == core[key], f"{label}: {key} {written[key]} != PD {core[key]}")
    for key in ("nbar", "sidelobe_db", "beta"):
        check(written.get(key, 0) == core[key], f"{label}: {key} {written.get(key)}")


def fmcw_map(raw, range_window, doppler_window):
    """FP64 FMCW processing: windowed orthonormal range FFT, then windowed, shifted Doppler FFT."""
    chirps, samples = raw.shape[-2:]
    profiles = np.fft.fft(raw * range_window, samples, axis=-1) / np.sqrt(samples)
    spectrum = np.fft.fft(profiles * doppler_window[:, None], chirps, axis=-2) / np.sqrt(chirps)
    return np.fft.fftshift(spectrum, axes=-2)


def fmcw(runner, tool):
    """FMCW windows per family against the PD cores' weights and records; refusals."""
    families = [f for f in FAMILIES if f != "none"]
    cores = pd_cores(tool, families)
    for family in families:
        processing = {
            "range": {"window": fmcw_window(family, FMCW_SAMPLES)},
            "doppler": {"window": fmcw_window(family, FMCW_CHIRPS)},
        }
        out = runner.work / f"fmcw-{family}"
        config = runner.work / f"fmcw-{family}.yaml"
        config.write_text(json.dumps(fmcw_scenario(out, processing)))
        code, stderr = runner.run(config, f"fmcw-{family}")
        check(code == 0, f"FMCW {family}: curf-run exit {code}\n{stderr[-2000:]}")
        rows = cpi.frames(out / "detections")
        check(len(rows) == 1, f"FMCW {family}: {len(rows)} detection frames")
        record = rows[0]
        rdmap = map_of(out, record)
        raw = cpi.raw_iq(out)[0]
        range_window = np.array(cores[("doppler", family, FMCW_SAMPLES)]["weights"])
        doppler_window = np.array(cores[("doppler", family, FMCW_CHIRPS)]["weights"])
        error = rel_l2(rdmap, fmcw_map(raw, range_window, doppler_window))
        check(error <= 1e-5, f"FMCW {family}: map relative L2 {error:.3e} exceeds 1e-5")
        same_record(record["range_taper"], cores[("taper", family, FMCW_SAMPLES)]["record"], family)
        same_record(
            record["range_taper"], cores[("doppler", family, FMCW_SAMPLES)]["record"], family
        )
        same_record(
            record["doppler_window"], cores[("doppler", family, FMCW_CHIRPS)]["record"], family
        )
        p = FMCW_PARAMETERS.get(family, {})
        parameters = (p.get("nbar", 4), p.get("sidelobe_db", 35.0), p.get("beta", 6.0))
        options = {"nbar": p.get("nbar", 0), "sidelobe_db": p.get("sidelobe_db", 0.0)}
        options["beta"] = p.get("beta", 0.0)
        gain = check_record(
            record["range_taper"],
            family,
            reference(family, FMCW_SAMPLES, *parameters),
            f"FMCW {family} range",
            **options,
        )
        gain = max(
            gain,
            check_record(
                record["doppler_window"],
                family,
                reference(family, FMCW_CHIRPS, *parameters),
                f"FMCW {family} Doppler",
                **options,
            ),
        )
        print(
            f"fmcw: {family}: map rel L2 {error:.3e}, records equal the PD cores', "
            f"worst gain relative error {gain:.3e}",
            flush=True,
        )
        shutil.rmtree(out)

    cases = (
        (
            "range",
            {"family": "custom", "coefficients": [1.0] * (FMCW_SAMPLES - 1)},
            "FMCW range FFT window (one coefficient per ADC sample): "
            "the custom window has 63 coefficients; it needs 64",
        ),
        (
            "doppler",
            {"family": "custom", "coefficients": [1.0] * (FMCW_CHIRPS + 1)},
            "FMCW Doppler FFT window (one coefficient per selected chirp): "
            "the custom window has 9 coefficients; it needs 8",
        ),
        ("range", {"family": "custom", "coefficients": [0.0] * FMCW_SAMPLES}, "are all zero"),
        ("doppler", {"family": "none"}, "window.family: unknown union tag"),
        ("doppler", "hamming", "window: "),
    )
    for index, (stage, window, message) in enumerate(cases):
        name = f"fmcw-err-{index}"
        document = fmcw_scenario(runner.work / name, {stage: {"window": window}})
        config = runner.work / f"{name}.yaml"
        config.write_text(json.dumps(document))
        code, stderr = runner.run(config, name)
        check(code != 0, f"FMCW {stage} window {window}: accepted")
        check(message in stderr, f"FMCW {stage} {window}: unexpected failure\n{stderr[-2000:]}")
        check(
            not (runner.work / name / "detections").exists(),
            f"FMCW {stage} {window}: the run started before refusing",
        )
        reason = next((line for line in stderr.splitlines() if message in line), message)
        print(f"fmcw errors: {stage} window refused: {reason.strip()}", flush=True)
    # The literal-coefficients key is gone; custom replaces it.
    name = "fmcw-err-coefficients"
    document = fmcw_scenario(runner.work / name, {"range": {"window_coefficients": [1.0] * 64}})
    config = runner.work / f"{name}.yaml"
    config.write_text(json.dumps(document))
    code, stderr = runner.run(config, name)
    check(code != 0 and "window_coefficients: unknown YAML key" in stderr, stderr[-2000:])
    print("fmcw errors: window_coefficients refused", flush=True)


def main():
    """Run one mode in a fresh work directory; delete it on success."""
    sdk, root = (Path(argument).resolve() for argument in sys.argv[1:3])
    mode = sys.argv[3]
    work = root / cpi.EXAMPLE_OUTPUT / f"cpi-windows-{mode}-{os.getpid()}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    runner = cpi.Runner(sdk, work)
    if mode == "weights":
        weights(runner, sys.argv[4])
    elif mode == "fmcw":
        fmcw(runner, sys.argv[4])
    else:
        {"endtoend": endtoend, "errors": errors}[mode](runner)
    # Delete the evidence on success; a failure keeps it for inspection.
    shutil.rmtree(work, ignore_errors=True)
    print(f"CPI windows {mode}: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
