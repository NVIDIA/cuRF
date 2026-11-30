# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Example range-Doppler maps from the dwell-timing scenarios.

Each case is one dwell of the timing scenario run through the full expanded PD
pipeline (pulse compression, range-Doppler, CFAR) with curf-run. The
detection writer saves the pipeline's own range-Doppler map, CFAR detections
and axes; this script stores them with the target truth in one .npz per case.
Run from the checkout root inside the development container, GPU mask set:

    python examples/simulation/pipelines/dwell-timing/study/rdm_gallery.py --sdk SDK \
        --run NAME [--only CASE ...]
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "examples/common/pipeline"))
import curf_pipeline as pipeline  # noqa: E402
import scenarios as sc  # noqa: E402

RADAR_M = np.array([0.0, 0.0, 20.0])

# name: (pulses, chip_s, targets, patches, code, chips, caption)
CASES = {
    "t10-k0": (64, 25e-9, 10, 0, "barker13", 13, "10 targets, no clutter"),
    "t100-k0": (64, 25e-9, 100, 0, "barker13", 13, "100 targets, no clutter"),
    "t100-k10k": (64, 25e-9, 100, 10_000, "barker13", 13, "100 targets, 10k clutter patches"),
    "t100-k100k": (64, 25e-9, 100, 100_000, "barker13", 13, "100 targets, 100k clutter patches"),
    "t100-k1m": (64, 25e-9, 100, 1_000_000, "barker13", 13, "100 targets, 1M clutter patches"),
    "p256-t100-k100k": (256, 25e-9, 100, 100_000, "barker13", 13, "256 pulses, 100 targets, 100k patches"),
    "c10ns-t100-k100k": (64, 10e-9, 100, 100_000, "barker13", 13, "10 ns chips, 100 targets, 100k patches"),
    "p4x256-t100-k100k": (64, 25e-9, 100, 100_000, "p4", 256, "P4 256 chips, 100 targets, 100k patches"),
}


def run_case(name, args, out):
    pulses, chip_s, n_targets, patches, code, chips, caption = CASES[name]
    d = out / name
    d.mkdir(parents=True, exist_ok=False)
    doc = sc.scenario(pulses, chip_s, n_targets, patches, 1, d, code=code, chips=chips)
    (d / "scenario.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    plugins = sorted((Path(args.sdk) / "lib/curf/plugins").resolve().glob("*.so"))
    plugin_args = [a for p in plugins for a in ("--plugin", str(p))]
    runner = str(Path(args.sdk).resolve() / "bin/curf-run")
    subprocess.run([runner, str(d / "scenario.yaml"), "--expand", str(d / "expanded.yaml"),
                    *plugin_args], check=True)

    # Keep the detection writer only, and raise the carrier limit the expansion
    # leaves at its default without clutter (see README finding 2).
    expanded = yaml.safe_load((d / "expanded.yaml").read_text())
    stages = expanded["stages"]
    dropped = [n for n, s in stages.items() if s["type"] == "curf.signal_io.signal_writer"]
    for n in dropped:
        del stages[n]
    expanded["flows"] = [f for f in expanded["flows"] if not any(e.split(".")[0] in dropped for e in f)]
    limits = expanded["execution"]["work_limits"]
    limits["max_carriers"] = max(limits["max_carriers"], 8 * n_targets * pulses)
    (d / "pipeline.yaml").write_text(yaml.safe_dump(expanded, sort_keys=False))
    detections = Path(
        next(s for s in stages.values() if s["type"] == "curf.signal_io.detection_writer")[
            "params"
        ]["output_dir"]
    )

    command = [runner, str(d / "pipeline.yaml"), *plugin_args]
    r = subprocess.run(command, capture_output=True, text=True)
    (d / "run.log").write_text(r.stdout + r.stderr)
    r.check_returncode()

    block = pipeline.detection_block(detections)
    truth = sc.targets(n_targets)
    position = np.array([t["position_m"] for t in truth]).reshape(-1, 3)
    velocity = np.array([t["velocity_m_s"] for t in truth]).reshape(-1, 3)
    line = position - RADAR_M
    range_m = np.linalg.norm(line, axis=1)
    radial = np.einsum("ij,ij->i", velocity, line) / np.maximum(range_m, 1e-9)
    np.savez_compressed(
        out / f"{name}.npz",
        rdmap_db=(20 * np.log10(np.abs(block["rdmap"]) + 1e-30)).astype(np.float32),
        detections=(block["detections"] != 0),
        range_m=block["axes"]["range_m"],
        velocity_mps=block["axes"]["velocity_mps"],
        truth_range_m=range_m,
        truth_radial_mps=radial,
        meta=json.dumps({"name": name, "caption": caption, "pulses": pulses, "chip_s": chip_s,
                         "targets": n_targets, "patches": patches, "code": code, "chips": chips,
                         "prf_hz": sc.PRF_HZ, "carrier_hz": sc.CARRIER_HZ}),
    )
    print(f"{name}: rdmap {block['rdmap'].shape}, {int((block['detections'] != 0).sum())} detections",
          flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sdk", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--only", nargs="*", default=list(CASES))
    args = parser.parse_args()
    out = HERE / "data/output" / args.run
    out.mkdir(parents=True, exist_ok=True)
    for name in args.only:
        run_case(name, args, out)


if __name__ == "__main__":
    main()
