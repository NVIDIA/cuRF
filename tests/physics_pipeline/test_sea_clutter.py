# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sea-clutter mechanism in a pipeline (refusals and polarized runs).

test_pd's PD pipeline with its point mechanism, scene and RCS model replaced by
curf.sea_clutter.ocean over curf.ocean_surface.sea (both installed with the SDK): the radar
at 60 m height, a 20 m x 20 m patch region at 80-100 m ground range (incidence 53-60 deg),
1 m patches, X band 9.65 GHz on the timeline and in the mechanism.

- Scalar antennas: the mechanism declares diagonal carriers only, so two scalar antennas are refused
  (nonzero exit, stderr names "polarized").
- Polarized antennas: H/H and V/V antennas run; the raw IQ is finite, exactly zero before the
  nearest patch's round trip (vacuum, noise off), nonzero over the region's delays, and VV
  carries more energy than HH (at 53-60 deg Bragg VV/HH > 1 and breaking is
  polarization-independent, so the calibrated VV/HH > 1 for every component; same seeds, so the
  same speckle draws).
- Carrier mismatch: a timeline carrier 6.7% from frequency_hz is refused (nonzero exit).

The run settings raise test_pd's work limits and device budget: about 1200 carriers per pulse and
the sea's tiles exceed pd.yaml's 1024 carriers and 32 MiB.
The mechanism's max_block_rows is the largest block's transmit rows (its 32 windows in pd.yaml,
which has no look-back; the default is 16),
since the scatter stage gives it no workspace and it sizes its block scratch in prepare.
"""

import curf_pipeline  # on sys.path via conftest
import numpy as np
import pytest
import yaml
from test_diagonal_carriers import H, V
from test_pd import PD, Radar, raw_iq

ROOT = curf_pipeline.ROOT
C0 = 299792458.0
FREQUENCY_HZ = 9.65e9
HEIGHT_M = 60.0
REGION = {"origin_m": [80.0, -10.0], "extent_m": [20.0, 20.0]}
OVERRIDES = [
    "execution.work_limits.max_carriers=1048576",
    "execution.work_limits.max_paths=1048576",
    "execution.work_limits.max_bytes=1073741824",
    "execution.device_budget_bytes=4294967296",
]


def sea_config(name, tx=None, rx=None, carrier_hz=FREQUENCY_HZ):
    """PD with the sea-clutter mechanism; polarized isotropic antennas when tx and rx are given."""
    document = yaml.safe_load((ROOT / PD).read_text())
    models = document["models"]
    epoch = models["pd_timing"]["params"]["epoch_gps_ns"]
    del models["scene"]
    del models["rcs"]
    models["platform"]["params"]["position_m"] = [0.0, 0.0, HEIGHT_M]
    models["sea"] = {
        "type": "curf.ocean_surface.sea",
        "params": {
            "epoch_gps_ns": epoch,
            "seed": 7,
            "sea_state": 3,
            "direction_deg": 0.0,
            "current_mps": [0.0, 0.0],
            "choppiness": 1.0,
            "mean_level_m": 0.0,
            "overrides": {},
            "region": {"center_m": [90.0, 0.0], "extent_m": [64.0, 64.0], "spacing_m": 0.25},
            "cascade": [],
            "second_order": {"enabled": False, "rank": 8},
        },
    }
    models["pd_points"] = {
        "type": "curf.sea_clutter.ocean",
        "models": {"sea": "sea"},
        "params": {
            "seed": 3,
            "region": REGION,
            "patch_spacing_m": 1.0,
            "frequency_hz": FREQUENCY_HZ,
            # The scratch and the sea's sampling are sized in prepare for this many TX rows.
            "max_block_rows": max(
                block["window_count"] for block in document["execution"]["blocks"]
            ),
        },
    }
    models["pd_timing"]["params"]["carrier_hz"] = carrier_hz
    if tx is not None:
        gain = float(models["pd_tx_pattern"]["params"]["power_gain"])
        for key, polarization in (("pd_tx_pattern", tx), ("pd_rx_pattern", rx)):
            models[key] = {
                "type": "curf.simulation.antenna.polarized",
                "params": {
                    "family": "isotropic",
                    "power_gain": gain,
                    "polarization": polarization.document,
                },
            }
        models["pd_timing"]["params"]["nominal_rx_jones"] = rx.nominal()
    directory = curf_pipeline.fresh_directory(ROOT / PD, "physics", f"{name}-config")
    path = directory / (ROOT / PD).name
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return path


@pytest.fixture(scope="module")
def radar() -> Radar:
    """Return the PD example's radar parameters."""
    return Radar(PD)


def first_sample(radar: Radar) -> int:
    """The last sample before the nearest patch's round trip (corner at 80 m ground range)."""
    nearest = np.hypot(REGION["origin_m"][0], HEIGHT_M)
    return int(np.floor((2.0 * nearest / C0 - radar.axis0_s) / radar.sample_step_s)) - 1


def test_unpolarized_refused(rejected_pipeline):
    """Diagonal carriers with scalar antennas are refused, naming polarized antennas."""
    stderr = rejected_pipeline(sea_config("sea-unpolarized"), "sea-unpolarized", OVERRIDES)
    assert "polarized" in stderr


def test_components_sea_refused_naming_wind(rejected_pipeline):
    """A sea without a wind field (ocean_surface.components) is refused, naming the field."""
    path = sea_config("sea-components", H, H)
    document = yaml.safe_load(path.read_text())
    epoch = document["models"]["sea"]["params"]["epoch_gps_ns"]
    document["models"]["sea"] = {
        "type": "curf.ocean_surface.components",
        "params": {
            "epoch_gps_ns": epoch,
            "mean_level_m": 0.0,
            "components": [
                {
                    "amplitude_m": 0.5,
                    "direction_deg": 0.0,
                    "angular_frequency_rad_s": 1.2,
                    "phase_rad": 0.0,
                }
            ],
        },
    }
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    stderr = rejected_pipeline(path, "sea-components", OVERRIDES)
    assert (
        "$.models.pd_points.models.sea: model curf.ocean_surface.components lacks fields "
        "that slot sea needs: wind_velocity" in stderr
    )


def test_carrier_mismatch_refused(rejected_pipeline):
    """A timeline carrier outside 1% of frequency_hz is refused."""
    config = sea_config("sea-mismatch", H, H, carrier_hz=9.0e9)
    rejected_pipeline(config, "sea-mismatch", OVERRIDES)


def test_polarized_runs(run_pipeline, radar):
    """H/H and V/V runs give finite echoes over the region's delays and VV energy > HH."""
    energy = {}
    for label, polarization in (("hh", H), ("vv", V)):
        config = sea_config(f"sea-{label}", polarization, polarization)
        run = run_pipeline(config, f"sea-{label}", OVERRIDES)
        iq = raw_iq(run, radar)[0].astype(np.complex128)
        assert np.all(np.isfinite(iq.real)) and np.all(np.isfinite(iq.imag))
        before = first_sample(radar)
        assert np.max(np.abs(iq[:, :before])) == 0.0, "energy before the nearest round trip"
        echo = iq[:, before + 1 :]
        assert np.max(np.abs(echo)) > 0.0
        energy[label] = float(np.sum(np.abs(echo) ** 2))
        print(f"{label}: echo energy {energy[label]:.6e}")
    assert energy["vv"] > energy["hh"]


def test_stepped_sar_current_phase_slope(run_pipeline):
    """Current gives a specular patch the two-way phase slope of a moving point.

    With the sea's time origin 30 s before the collection, the patch still starts the
    collection on its footprint: against the run without current, its first pulse has no
    added delay across the steps. Measured from the sea's origin, the drift (30 m along x)
    would delay it by about 15.4 m.
    """
    example = ROOT / "examples/synthetic-aperture-radar/spotlight-sar"
    template = example / "config/sar-fd-scenario.yaml"
    iq = {}
    for speed, early_s in ((0, 0), (1, 0), (0, 30), (1, 30)):
        label = f"sea-sar-current-{speed}" + (f"-early-{early_s}" if early_s else "")
        document = curf_pipeline.load_yaml(template)
        del document["scene"]
        document["platform"] = {"position_m": [0, 0, 500]}
        radar = document["radar"]
        del radar["transmission_ids"]
        radar.update(carrier_hz=9.5e9, pulses=16, prf_hz=100, samples=65)
        radar["waveform"]["bandwidth"] = 400e6
        radar["antenna"] = {
            "type": "polarized",
            "family": "isotropic",
            "polarization": {"kind": "H"},
        }
        document["processing"]["image"]["center_m"] = [300, 0, 0]
        document["execution"]["pulses_per_block"] = 8
        document["sea"] = {
            "surface": {
                "seed": 7,
                "sea_state": 0,
                "overrides": {"wind_speed_mps": 6.5},
                "current_mps": [speed, 0],
                "region": {"center_m": [300, 0], "extent_m": [32, 32], "spacing_m": 0.5},
                "second_order": {"enabled": False},
            },
            "clutter": {
                "seed": 7,
                "region": {"origin_m": [299.5, -0.5], "extent_m": [1, 1]},
                "patch_spacing_m": 1,
                "components": {
                    "bragg": False,
                    "breaking": False,
                    "modulation": False,
                    "speckle": False,
                },
                "sea_time_step_s": 0,
            },
        }
        if early_s:
            document["sea"]["surface"]["epoch_gps_ns"] = document["epoch_gps_ns"] - early_s * 10**9
        path = curf_pipeline.fresh_directory(template, "physics", label + "-config") / template.name
        path.write_text(yaml.safe_dump(document))
        run = run_pipeline(path, label)
        iq[speed, early_s] = np.concatenate(run.blocks("signal-data.c64le")).reshape(16, 65)

    # The first pulse's mean phase step across the 6.25 MHz steps, current against still: below
    # 0.26 rad (1 m of delay) for both origins. The 15.4 m delay would step 4.03 rad (2.25 rad
    # wrapped).
    for early_s in (0, 30):
        first = iq[1, early_s][0].astype(np.complex128) / iq[0, early_s][0]
        step = np.angle(np.sum(first[1:] * first[:-1].conj()))
        print(f"sea origin {early_s} s early: first-pulse step against still {step:.4f} rad")
        assert abs(step) < 0.26

    ratio = iq[1, 0][[0, -1]][:, [8, 56]].astype(np.complex128) / iq[0, 0][[0, -1]][:, [8, 56]]
    edge = ratio[:, 1] * ratio[:, 0].conj()
    phase = np.angle(edge[1] * edge[0].conj())
    drift_m = 15 / 100
    range_delta_m = np.hypot(300 + drift_m, 500) - np.hypot(300, 500)
    expected = -4 * np.pi * (48 * 6.25e6) * range_delta_m / C0
    assert phase == pytest.approx(expected, abs=0.025)
