# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent host design and execution study for D2 finite pulse compression."""

import argparse
import json
from dataclasses import dataclass
from math import ceil
from statistics import median
from time import perf_counter_ns

import numpy as np

# Provisional study gates, recorded before comparing supports. All cases use the same
# design-error budget. These are separate from floating-point execution tolerances.
BUDGET = {
    "peak_error_db": 0.5,
    "peak_phase_rad": 0.03,
    "width_error_samples": 0.25,
    "pslr_error_db": 1.0,
    "islr_error_db": 1.0,
    "tail_fraction": 0.01,
}
DENSE_BINS = 16384
EXECUTION_TOLERANCE = 2e-12


@dataclass(frozen=True)
class Case:
    """A sampled reference and its explicitly chosen baseband interval."""

    name: str
    reference: np.ndarray
    band: tuple[float, float]


def cases():
    """Use cycles/sample. Chirp frequencies are the explicit authored band endpoints."""
    for name, length, band in (
        ("lfm_even", 64, (-0.23, 0.23)),
        ("lfm_odd_off_center", 63, (-0.08, 0.39)),
        # Stress the support policy with a narrow band close to Nyquist.
        ("lfm_narrow_edge", 64, (0.472, 0.499)),
    ):
        t = (np.arange(length) + 0.5) / length
        lo, hi = band
        phase = 2 * np.pi * length * (lo * t + (hi - lo) * t**2 / 2)
        yield Case(name, np.exp(1j * phase), band)
    yield Case(
        "barker13",
        np.array([1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1]),
        (-0.42, 0.42),
    )
    k = np.arange(16)
    yield Case("polyphase16", np.exp(1j * np.pi * k**2 / 16), (-0.5, 0.5))


def support(reference_length, length):
    """Anchor the D1 support at lag zero and extend on both sides for this candidate."""
    extension = length - reference_length
    left = -(reference_length - 1) - extension // 2
    return np.arange(left, left + length)


def sampled_window(grid, band):
    """Place a discrete Hamming taper on the selected signed bins."""
    in_band = (grid >= band[0]) & (grid <= band[1])
    if not in_band.any():
        raise ValueError("Band contains no design-grid bin")
    weights = np.zeros(grid.size)
    # Use increasing-frequency bin order even though the FFT consumes natural order.
    ordered = np.argsort(grid)
    selected = ordered[in_band[ordered]]
    weights[selected] = np.hamming(len(selected))
    return weights


def design(reference, weights, lags, centered=False):
    """An FFT-based design candidate. Filter coefficients are indexed by signed lags."""
    if centered:
        weights = np.fft.ifftshift(weights)
    grid_size = len(weights)
    if grid_size < max(len(reference), len(lags)):
        raise ValueError("Design grid must distinguish every reference and filter tap")
    periodic = np.fft.ifft(weights * np.fft.fft(reference, grid_size).conj())
    return periodic[lags % grid_size]


def dense_truth(case, grid_size, taps, lags):
    """Direct forward and inverse DFT sums on an independent midpoint frequency grid."""
    grid = (np.arange(grid_size) + 0.5) / grid_size - 0.5
    lo, hi = case.band
    selected = grid[(grid >= lo) & (grid <= hi)]
    position = (selected - lo) / (hi - lo)
    weights = 0.54 - 0.46 * np.cos(2 * np.pi * position)
    reference = np.exp(-2j * np.pi * np.outer(selected, np.arange(len(case.reference))))
    ref_spectrum = reference @ case.reference
    desired = weights * ref_spectrum.conj()
    total_energy = np.vdot(desired, desired).real / grid_size

    def inverse(spectrum, indices):
        # Bound memory independently of case length and quadrature resolution.
        return np.concatenate(
            [
                np.exp(2j * np.pi * np.outer(chunk, selected)) @ spectrum / grid_size
                for chunk in np.array_split(indices, max(1, (len(indices) + 31) // 32))
            ]
        )

    return inverse(desired, taps), inverse(ref_spectrum * desired, lags), total_energy


def width_db3(response, zero):
    """Interpolate the mainlobe width between half-power crossings."""
    amplitude = np.abs(response) / abs(response[zero])

    def crossing(side):
        interior = np.flatnonzero(side < 1 / np.sqrt(2))
        if not len(interior) or interior[0] == 0:
            raise ValueError("No interpolable -3 dB crossing")
        i = interior[0]
        return i - 1 + (side[i - 1] - 1 / np.sqrt(2)) / (side[i - 1] - side[i])

    return crossing(amplitude[zero:]) + crossing(amplitude[zero::-1])


def sidelobe_mask(response, zero):
    """Use the first local minimum on each side of lag zero."""

    def minimum(side):
        minima = np.flatnonzero((side[1:-1] <= side[:-2]) & (side[1:-1] < side[2:]))
        if not len(minima):
            raise ValueError("No mainlobe boundary in oracle interval")
        return minima[0] + 1

    indices = np.arange(len(response)) - zero
    return (indices < -minimum(np.abs(response[zero::-1]))) | (
        indices > minimum(np.abs(response[zero:]))
    )


def sidelobes(response, mask, zero):
    """Compute peak and integrated sidelobe ratios in decibels."""
    power = np.abs(response) ** 2
    if not np.any(power[mask]):
        # Candidate with no samples in the oracle's sidelobe region. A finite
        # error in decibels is undefined and the candidate fails that budget.
        return None, None
    return (
        10 * np.log10(np.max(power[mask]) / power[zero]),
        10 * np.log10(np.sum(power[mask]) / np.sum(power[~mask])),
    )


def linear_truth(samples, coefficients, first, lags):
    """Evaluate direct finite convolution on the requested lag grid."""
    full = np.convolve(samples, coefficients)
    index = lags - first
    result = np.zeros(len(lags), dtype=complex)
    inside = (index >= 0) & (index < len(full))
    result[inside] = full[index[inside]]
    return result


def check_execution(coefficients, first, reference):
    """Check finite execution, origin, overlap and scaling independent of design quality."""
    rng = np.random.default_rng(70)
    n = 3 * len(coefficients) + 7
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    largest_lag = first + len(coefficients) - 1
    valid = np.arange(largest_lag, n + first)
    modes = (np.arange(n), np.arange(first, n + largest_lag), valid)
    minimum_fft = n + len(coefficients) - 1
    for length in (minimum_fft, minimum_fft + 5, 2 ** (minimum_fft - 1).bit_length()):
        observed = np.fft.ifft(np.fft.fft(x, length) * np.fft.fft(coefficients, length))
        for lags in modes:
            expected = linear_truth(x, coefficients, first, lags)
            i = lags - first
            padded = np.zeros(len(lags), dtype=complex)
            inside = (i >= 0) & (i < minimum_fft)
            padded[inside] = observed[i[inside]]
            np.testing.assert_allclose(
                padded, expected, rtol=EXECUTION_TOLERANCE, atol=EXECUTION_TOLERANCE
            )

    # A split recording supplies exactly L-1 samples of overlap.
    cut = n // 2
    a = np.convolve(x[:cut], coefficients, mode="valid")
    b = np.convolve(x[cut - len(coefficients) + 1 :], coefficients, mode="valid")
    np.testing.assert_allclose(np.concatenate((a, b)), linear_truth(x, coefficients, first, valid))

    for echo_offset in (-len(reference) // 2, len(coefficients)):
        indices = np.arange(n) - echo_offset
        echo = np.zeros(n, dtype=complex)
        inside = (indices >= 0) & (indices < len(reference))
        echo[inside] = (0.5 + 0.75j) * reference[indices[inside]]
        expected = linear_truth(echo, coefficients, first, modes[1])
        observed = np.fft.ifft(
            np.fft.fft(echo, minimum_fft) * np.fft.fft(coefficients, minimum_fft)
        )
        np.testing.assert_allclose(
            observed, expected, atol=EXECUTION_TOLERANCE, rtol=EXECUTION_TOLERANCE
        )


def generated_grid(length, band):
    """Proposed deterministic generated-bin grid, independent of execution padding."""
    minimum = max(8 * length, ceil(256 / (band[1] - band[0])))
    return 2 ** (minimum - 1).bit_length()


def evaluate(case):
    """Compare finite supports and design grids against the independent response."""
    m = len(case.reference)
    largest_multiplier = 8 if case.name == "lfm_narrow_edge" else 4
    tap_lags = support(m, largest_multiplier * m)
    span = largest_multiplier * m
    response_lags = np.arange(-span, span + 1)
    zero = span
    dense_taps, desired, energy = dense_truth(case, DENSE_BINS, tap_lags, response_lags)
    _, coarser, _ = dense_truth(case, DENSE_BINS // 2, tap_lags, response_lags)
    dense_change = np.max(np.abs(coarser - desired)) / abs(desired[zero])
    if dense_change > 5e-4:
        raise AssertionError("Independent quadrature has not converged")
    mask = sidelobe_mask(desired, zero)
    ideal_sidelobes = sidelobes(desired, mask, zero)
    ideal_width = width_db3(desired, zero)
    baseline = linear_truth(case.reference, case.reference[::-1].conj(), 1 - m, response_lags)
    baseline_sidelobes = sidelobes(baseline, mask, zero)
    rows = []
    for multiplier in (1, 2, 4, 8):
        if multiplier > largest_multiplier:
            break
        lags = support(m, multiplier * m)
        grid_base = 2 ** (8 * len(lags) - 1).bit_length()
        grids = (grid_base - 1, grid_base, 2 * grid_base)
        if largest_multiplier == 8:
            grids += (16384, 32768)
        proposed_grid = generated_grid(len(lags), case.band)
        for grid_size in sorted({*grids, proposed_grid}):
            weights = sampled_window(np.fft.fftfreq(grid_size), case.band)
            coefficients = design(case.reference, weights, lags)
            centered = design(case.reference, np.fft.fftshift(weights), lags, centered=True)
            np.testing.assert_array_equal(coefficients, centered)
            identity = design(case.reference, np.ones(grid_size), lags)
            identity_expected = np.zeros(len(lags), dtype=complex)
            in_reference = (lags >= 1 - m) & (lags <= 0)
            identity_expected[in_reference] = case.reference[-lags[in_reference]].conj()
            np.testing.assert_allclose(identity, identity_expected, atol=EXECUTION_TOLERANCE)
            check_execution(coefficients, lags[0], case.reference)
            response = linear_truth(case.reference, coefficients, lags[0], response_lags)
            peak_ratio = response[zero] / desired[zero]
            pslr, islr = sidelobes(response, mask, zero)
            retained = dense_taps[lags - tap_lags[0]]
            filters_error = np.linalg.norm(coefficients - retained) / np.linalg.norm(retained)
            metrics = {
                "peak_error_db": abs(20 * np.log10(abs(peak_ratio))),
                "peak_phase_rad": abs(np.angle(peak_ratio)),
                "width_error_samples": abs(width_db3(response, zero) - ideal_width),
                "pslr_error_db": None if pslr is None else abs(pslr - ideal_sidelobes[0]),
                "islr_error_db": None if islr is None else abs(islr - ideal_sidelobes[1]),
                "tail_fraction": max(0.0, 1 - np.vdot(retained, retained).real / energy),
            }
            gain = response[zero]
            unit_peak = linear_truth(case.reference, coefficients / gain, lags[0], np.array([0]))
            np.testing.assert_allclose(unit_peak, 1, atol=EXECUTION_TOLERANCE)
            normalized = coefficients / np.linalg.norm(coefficients)
            np.testing.assert_allclose(np.linalg.norm(normalized), 1, atol=EXECUTION_TOLERANCE)
            elapsed = []
            for _ in range(10):
                start = perf_counter_ns()
                design(case.reference, weights, lags)
                elapsed.append((perf_counter_ns() - start) / 1000)
            rows.append(
                dict(
                    case=case.name,
                    samples=m,
                    taps=len(lags),
                    design_bins=grid_size,
                    proposed_grid=grid_size == proposed_grid,
                    first_lag=int(lags[0]),
                    last_lag=int(lags[-1]),
                    peak_lag=int(response_lags[np.argmax(np.abs(response))]),
                    baseline_pslr_db=baseline_sidelobes[0],
                    ideal_pslr_db=ideal_sidelobes[0],
                    pslr_db=pslr,
                    islr_db=islr,
                    width_samples=width_db3(response, zero),
                    dense_change=dense_change,
                    relative_tap_error=filters_error,
                    design_us=median(elapsed),
                    packed_complex_values=(256 + 1) * (1024 + len(lags) - 1),
                    passes=all(
                        metrics[key] is not None and metrics[key] <= limit
                        for key, limit in BUDGET.items()
                    )
                    and response_lags[np.argmax(np.abs(response))] == 0,
                    **metrics,
                )
            )
    return rows


def main():
    """Run the study and report the tested candidates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit candidate measurements as JSON.")
    args = parser.parse_args()
    rows = [row for case in cases() for row in evaluate(case)]
    if args.json:
        print(
            json.dumps(
                {"budget": BUDGET, "rows": rows},
                allow_nan=False,
                default=lambda value: value.item(),
                indent=2,
            )
        )
        return
    print("case taps grid peak_dB phase_rad width_error PSLR_error ISLR_error tail_pct pass")
    for row in rows:
        printable = {key: float("nan") if value is None else value for key, value in row.items()}
        print(
            "{case} {taps} {design_bins} {peak_error_db:.3f} {peak_phase_rad:.3f} "
            "{width_error_samples:.3f} {pslr_error_db:.3f} {islr_error_db:.3f} "
            "{tail_fraction:.3%} {passes}".format(**printable)
        )


if __name__ == "__main__":
    main()
