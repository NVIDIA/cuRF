# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Re-arming one prepared Session for the next dwell (closed-loop dwells).

The pipeline is an expanded PD scenario: three point targets (Swerling 0, 1 and 2), land
clutter with internal motion (wind 5 m/s, so the radar is at 10 GHz, within Billingsley's
range), receiver noise, a 256-pulse CPI in blocks of 64, and schedule, scatter, synthesize,
receive, the raw writer, pulse compression, range-Doppler, CFAR and the detection writer,
run through a Session (two blocks in flight, CUDA graphs on) by the installed rearm_check.

Modes:
- ``equivalence``: 5 dwells closed loop, with irregular start gaps (the last one the
  default start, where dwell 3 ends) and targets moved and changed in count within the
  capacity. Each dwell k equals, byte for byte (raw IQ, map, CFAR outputs, frames.jsonl), a
  fresh Session running one dwell from the original pipeline YAML with only these changes:
  the timeline epoch E_k, collection_id c_k and transmission IDs T + k max(T); the block
  epochs E_k; the scene epoch and targets of dwell k (same target_capacity); the land-clutter
  motion reference pinned to E_0. The platform reference (already explicit) and the RD
  reference (default: the collection epoch, so tnow is 0 in both runs) stay as configured.
  Consecutive dwells write different IQ, and the whole closed loop run twice is
  byte-identical. Negative control: a fresh dwell 1 without the pinned motion reference
  differs.
- ``generated``: the same comparison for generated PD timing over 3 dwells: with fill pulses
  and look-back through the whole chain (the fills' IDs come after the receive IDs in T), and
  with jittered pulse times (redrawn per dwell from the collection and transmission IDs)
  through the simulation stages and the raw writer, since range-Doppler needs a uniform PRI.
  With the look-back exactly two PRIs, the redrawn jitter changes which earlier pulses some
  windows hear, so the re-arm is refused (twice, deterministically), nothing changes and
  the Session closes cleanly.
- ``ids``: no clutter or noise, three static targets, 3 dwells: the Swerling-1 echo
  amplitude is constant over a dwell's pulses and differs between dwells; the Swerling-2
  amplitude differs pulse to pulse; Swerling 0 is constant throughout. With an authored RD
  reference_epoch_gps_ns = E_0, the map's tnow is E_k - E_0 (the reference stays fixed).
- ``codes``: the ``equivalence`` loop with the phase code also replaced at dwells 1, 2
  and 4: Barker-13, then a 13-chip custom code (one chip 4e-13 off unit magnitude, so the
  normalization is exercised), then a 13-chip P4 polyphase code, then Barker-13 again. Each
  dwell equals, byte for byte, a fresh run whose waveform is the ``phase_code`` family with
  the replaced chips written at round-trip precision (dwell 0 keeps ``barker13``). Dwell 4
  also equals a fresh run configured as ``barker13``: both families give the same form. A
  negative control: a fresh dwell 1 keeping Barker-13 differs, so the code took effect.
  Then a named ``polyphase`` P4 base code, replaced at dwell 1, matches its fresh runs too
  (named and authored codes build the same edges and support).
- ``codes_taper``: the same loop with a Hann range taper on pulse compression, so the
  matched-filter rebuild covers the taper.
- ``refusals``: every refused re-arm rearm_check tries fails with its message (rearm_check
  refusals), and that run's two dwells equal, byte for byte, a run without the refused calls.
  A restage of the configured dwell is refused by a writer after the timeline has staged it
  (rearm_check refused_restage), and the two dwells after it equal a run without it.
  The valid re-arm also replaces the code; the chip refusals (wrong count, non-unit, zero,
  NaN or infinite chips, an unknown model, a model that is not a waveform, a repeated
  waveform) carry the rest of that update, and none of it may apply. Before dwell 2, which
  keeps the code, updates with valid but different chips are refused on an overlapping start
  and on too many targets; dwell 2 still equals the run without them, so no code leaked. An
  LFM waveform (a pulsed model with no chips) refuses chips with not_supported, and its next
  dwell equals a run without that call.
  One refusal comes after the timeline has staged its restart (a writer's collection
  directory already exists). A writer that cannot create its directory fails in apply, which
  latches the run fault for push, step and re-arm. A block pushed twice is refused. A
  sea-clutter pipeline is refused up front, naming the component. A receiver phase-error
  effect is re-armed: each of its dwells equals, byte for byte, a fresh run whose effect lists
  that dwell's transmission IDs (T + k max(T)).

- ``motions``: no clutter, receiver noise on. The platform is curf.simulation.platform.sampled
  and the three targets ride bodies (kinematics_entity): two sampled bodies (one with
  attitudes) and one linear body. Each dwell's knots cover that dwell only, so the re-arms
  must replace them through DwellUpdate::motions (dwell 1: platform and both sampled bodies,
  with more knots than authored; dwell 2: fewer knots, covering dwells 2 and 3; dwell 3: no
  update). Each dwell equals, byte for byte (raw IQ and detections), a fresh run configured
  with that dwell's knots, collection and IDs; the closed loop repeats exactly; without the
  new knots dwell 1 fails outside the knots. Then rearm_check motion_refusals refuses an unknown
  model, the timeline, the linear body, a model named twice, more knots than knot_capacity,
  decreasing times, a quaternion off unit norm and a null knot array, and its dwells equal a
  run without those calls.
- ``trajectories``: no clutter, receiver noise on. The scene is a trajectory scene
  (curf.simulation.scene.points with ``trajectory``): its targets follow knots on one
  shared grid that covers only the current dwell, so every re-arm replaces them through
  DwellTargets::trajectory (dwell 1: five targets on 12 knots with derived velocities; dwell
  2: two targets with authored velocities on 4 knots covering dwells 2 and 3; dwell 3: no
  update). Each dwell equals, byte for byte (raw IQ and detections), a fresh run configured
  with that dwell's trajectory, collection and IDs; the closed loop repeats exactly. A
  second loop goes to no targets and back to three, without CUDA graphs: a re-arm to an
  empty scene changes the captured graphs' topology, which the graph update refuses for
  plain targets too. Without new knots dwell 1 fails outside the knots. rearm_check
  trajectory_refusals refuses more targets than target_capacity, more knots than
  knot_capacity, decreasing or repeated times, nonfinite knots, wrong array sizes, a null
  array and plain targets, and its dwells equal a run without those calls; a trajectory for
  the plain scene of the ``equivalence`` pipeline is refused. Then the dwell-0 pipeline run
  by curf-run from YAML is compared with the same knots as one
  curf.simulation.platform.sampled body per target (the target at the body origin): the
  maximum absolute and relative raw IQ differences are printed, and the raw IQ must be
  byte-identical on x86-64 (elsewhere, or with --tolerance-comparison, within 1e-6 of the
  peak magnitude); the comparison used is printed. A re-arm carrying
  a trajectory whose apply fails (rearm_check apply_fault: the raw writer cannot create its
  collection directory) latches io_error for push, step and the next re-arm.
- ``combined``: the trajectories pipeline with a sampled platform and the Barker-13 code.
  Dwells 1 and 2 each re-arm with a trajectory, new platform knots and new chips (a custom
  13-chip code, then P4) in one update, and dwell 3 keeps them; every dwell equals, byte for
  byte (raw IQ and detections), a fresh run configured with that dwell's trajectory, knots,
  code, collection and IDs. rearm_check combined_refusals then refuses, before dwell 3,
  dwell 1's update (different from the current parts) with exactly one of the three invalid
  (too few chips, decreasing trajectory times, decreasing platform knot times), and its
  dwells equal a run without those calls, so none of the three applied.
- ``id_offset``: receiver noise, Swerling 0, 1 and 2 targets, no clutter. With M the largest
  configured transmission ID (fills included): dwell 2 of a pipeline re-armed twice equals
  dwell 1 of one configured with collection_id + 1, its epoch and transmission_id_offset M,
  and the one dwell of one configured with collection_id + 2 and offset 2M (raw IQ and
  detections, byte for byte). An offset of 100 equals the IDs moved by 100 explicitly, its
  re-arm equals the IDs moved by 100 + M with collection_id + 1, and it differs from offset
  0. The same with history pulses (fills) through the whole chain, and with jittered pulse
  times through the simulation stages and the raw writer.

- ``params``: parameter entries (``DwellUpdate::params``), with wide analytic Gaussian
  antennas, the receive reference H and a receiver gain after the noise. On the closed-loop
  pipeline, whose processing and writer stages do not follow parameter replacement
  (``IParamUpdateStage``), a re-arm carrying a new timeline carrier, a new antenna mounting, a
  new gain or a new peak power is each refused with not_supported, naming the raw writer; the
  re-arm without entries that follows and its dwell equal, byte for byte (raw IQ and
  detections), a run without the refused calls. On the same pipeline with only the simulation
  stages, land clutter refuses the new carrier, a new range gate start (axis0) and a waveform
  of another support or bandwidth (not_supported, from the clutter model), while re-arms
  without entries, with a new peak power that keeps the carrier, and with the new mounting and
  gain are accepted and their dwells run.

- ``trajectory_bodies``: the sampled-body comparison of ``trajectories`` alone, followed by
  controls: one raw IQ sample moved by 2e-6 of the peak must be reported as a mismatch, and
  one moved by 0.5e-6 of the peak must be accepted (under byte equality, both are reported).

--tolerance-comparison selects the tolerance comparison of the sampled-body route on any
architecture; the run fails unless every comparison of the route it made used it.

Runs write beneath the pulse-Doppler point-target example's data/output/rearm.
Successful runs are deleted.

Usage: check_rearm.py SDK_PREFIX REPOSITORY_ROOT MODE [--tolerance-comparison]
"""

import cmath
import copy
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

sys.dont_write_bytecode = True
TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS / "cpi_blocks"))
import check_cpi as cpi  # noqa: E402

# rearm_check reads its run context from a file. This one matches test_pd's PD pipeline (its
# identity, clock and phase reference); Rearm derives the expanded scenarios' from it.
FIVE_SWERLING = "tests/data/run-context/five-swerling.yaml"

PULSES, BLOCK = 256, 64
CAPACITY = 5
GAPS_NS = (3_000_000, 17_250_000, 500)  # after dwells 0, 1 and 2; dwell 4 starts by default
# A jitter seed for which dwell 0 of the exact two-PRI look-back case hears the pulse two
# before every block's first window (found by search; seeds 1-5 do not), so every block of
# dwell 0 has its two history rows.
JITTER_EDGE_SEED = 6
HEIGHT_M = 10.0
CARRIER_HZ = 10.0e9
WIND_MPS = 5.0
SWERLING = {"swerling_0": 0, "swerling_1": 1, "swerling_2": 2}
BARKER13 = [complex(s, 0) for s in (1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1)]
CUSTOM13 = [
    cmath.exp(1j * a)
    for a in (0.0, 0.7, 2.1, -1.3, 3.0, -2.6, 0.2, 1.9, -0.4, 2.8, -1.9, 1.1, -3.1)
]
CUSTOM13[5] *= 1 + 4e-13  # within the 1e-12 tolerance; the normalization must match too
P4_13 = [cmath.exp(1j * (math.pi * j * j / 13 - math.pi * j)) for j in range(13)]


def check(condition, message):
    """Raise AssertionError with `message` unless `condition` holds."""
    if not condition:
        raise AssertionError(message)


def scenario(out, clutter=True, noise=True, static=False):
    """The cpi_blocks targets as Swerling 0, 1 and 2, 10 m up, with land clutter and noise.

    The radar is at X band so that the clutter has internal motion (Billingsley's model is
    defined up to 12 GHz): the motion's clock is the land-clutter reference epoch.
    """
    document = cpi.scenario(PULSES, BLOCK, out, noise=noise)
    document["radar"]["carrier_hz"] = CARRIER_HZ
    document["platform"]["position_m"] = [0, 0, HEIGHT_M]
    document["scene"]["target_capacity"] = CAPACITY
    for target, model in zip(document["scene"]["targets"], SWERLING, strict=True):
        target["position_m"][2] = HEIGHT_M
        target["fluctuation"] = model
        if static:
            target["velocity_m_s"] = [0, 0, 0]
    if clutter:
        document["clutter"] = {
            "max_patches": 1000,
            "regions": [
                {
                    "shape": {
                        "annulus": {
                            "center_m": [0, 0],
                            "range_m": [20.0, 180.0],
                            "azimuth_deg": [20.0, 80.0],
                        }
                    },
                    "terrain": {"gamma_db": -20},
                    "distribution": {"family": "k", "shape": 1.0},
                    "wind_mps": WIND_MPS,
                    "patch_spacing_m": 10.0,
                    "seed": 11,
                }
            ],
        }
    return document


class Rearm:
    """Expands scenarios with curf-run and runs rearm_check."""

    def __init__(self, sdk, root, work, tolerance=False):
        self.runner = cpi.Runner(sdk, work)
        self.sdk, self.root, self.work = sdk, root, work
        # The sampled-body comparison: tolerance selected explicitly, and the comparisons run.
        self.tolerance = tolerance
        self.comparisons = []
        self.check = sdk / "lib" / "curf" / "test-bin" / "rearm_check"
        # The run context curf-run builds for the expanded scenarios: their identity
        # (1, 1, 1) and test_pd's clock and phase reference at the scenarios' epoch.
        context = yaml.safe_load((root / FIVE_SWERLING).read_text())
        context.update(run_id=1, scenario_id=1, scene_version=1)
        self.context = work / "run-context.yaml"
        self.context.write_text(yaml.safe_dump(context, sort_keys=False))

    def expand(self, document, name):
        """The pipeline document a scenario expands to, set up for a Session."""
        config = self.work / f"{name}-scenario.yaml"
        config.write_text(json.dumps(document))
        expanded = self.work / f"{name}-expanded.yaml"
        code, stderr = self.runner.run(config, f"{name}-expand", ["--expand", str(expanded)])
        check(code == 0, f"{name}: expand exit {code}\n{stderr[-2000:]}")
        pipeline = yaml.safe_load(expanded.read_text())
        execution = pipeline["execution"]
        execution["host_memory_budget"] = 1 << 30
        execution["blocks_in_flight"] = 2
        execution["cuda_graphs"] = True
        return pipeline

    def invoke(self, arguments, name):
        """Run rearm_check; return (exit code, stdout, stderr)."""
        command = [str(self.check), *map(str, arguments)]
        for plugin in self.runner.plugins:
            command += ["--plugin", str(plugin)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=600)
        (self.work / f"{name}.stdout.log").write_text(result.stdout)
        (self.work / f"{name}.stderr.log").write_text(result.stderr)
        return result.returncode, result.stdout, result.stderr

    def run(self, pipeline, plan, name, mode="run", extra=()):
        """Write `pipeline` with its writers under work/name and run it; return that directory."""
        out = self.work / name
        document = writers_to(copy.deepcopy(pipeline), out)
        config = self.work / f"{name}.yaml"
        config.write_text(json.dumps(document))
        plan_path = self.work / f"{name}.plan"
        plan_path.write_text(plan_text(plan))
        code, stdout, stderr = self.invoke([mode, config, self.context, plan_path, *extra], name)
        check(code == 0, f"{name}: rearm_check exit {code}\n{stdout[-3000:]}\n{stderr[-3000:]}")
        print(stdout.strip())
        return out


def writers_to(pipeline, out):
    """Point every writer stage at out/<stage>."""
    for name, stage in pipeline["stages"].items():
        if "output_dir" in stage.get("params", {}):
            stage["params"]["output_dir"] = str(out / name)
    return pipeline


def plan_text(plan):
    """rearm_check's plan: one group per dwell after dwell 0."""
    lines = []
    for dwell in plan:
        start = "default" if dwell["start"] is None else str(dwell["start"])
        targets = dwell["targets"]
        scene = "-" if targets is None else "scene"
        rows = targets or []
        lines.append(f"dwell {start} {scene} {dwell['anchor']} {len(rows)}")
        for t in rows:
            p, v = t.get("position_m", [0.0] * 3), t.get("velocity_m_s", [0.0] * 3)
            lines.append(
                " ".join(
                    [str(t["id"]), str(SWERLING[t["fluctuation_model"]])]
                    + [repr(float(x)) for x in (*p, *v, t["rcs_sqm"])]
                )
            )
        knots = dwell.get("trajectory")
        if knots is not None:
            authored = all("velocities_m_s" in t for t in rows) and bool(rows)
            lines.append(
                f"trajectory {knots['epoch_gps_ns']} {len(knots['times_s'])} {int(authored)}"
            )
            lines.append(" ".join(repr(float(x)) for x in knots["times_s"]))
            for key in ("positions_m", "velocities_m_s") if authored else ("positions_m",):
                for t in rows:
                    lines.append(" ".join(repr(float(x)) for row in t[key] for x in row))
        chips = dwell.get("chips")
        if chips is not None:
            values = " ".join(f"{c.real!r} {c.imag!r}" for c in chips)
            lines.append(f"chips waveform {len(chips)} {values}")
        for model, knots in dwell.get("motions", {}).items():
            times = knots["times_s"]
            velocities, attitudes = knots.get("velocities_m_s"), knots.get("attitudes")
            lines.append(
                f"motion {model} {knots['epoch_gps_ns']} {len(times)} "
                f"{int(velocities is not None)} {int(attitudes is not None)}"
            )
            for i, t in enumerate(times):
                row = [t, *knots["positions_m"][i]]
                if velocities is not None:
                    row += velocities[i]
                if attitudes is not None:
                    row += attitudes[i]
                lines.append(" ".join(repr(float(x)) for x in row))
    return "\n".join(lines) + "\n"


def timeline_end_ns(pipeline):
    """The collection duration rearm uses for a default start.

    It is the nominal end of the last window of the expanded scenario's generated fixed-PRF
    timing.
    """
    timing = pipeline["models"]["timeline"]["params"]["timing"]
    end_s = timing["start_time_s"] + float(timing["pulse_count"]) * (1 / timing["prf_hz"])
    return int(np.floor(end_s * 1e9 + 0.5))


def offset_ids(timeline, k):
    """Offset the timeline to dwell k's transmission IDs T + k max(T).

    T is the listed IDs, or the generated rule's (window j is F + j, the fills follow), whose
    largest ID is F + pulses + fills - 1.
    """
    if "transmission_ids" in timeline:
        ids = timeline["transmission_ids"]
        timeline["transmission_ids"] = [t + k * max(ids) for t in ids]
        return
    timing = timeline["timing"]
    first = timing["first_transmission_id"]
    largest = first + timing["pulse_count"] + timing.get("fill_count", 0) - 1
    timing["first_transmission_id"] = first + k * largest


def target(identifier, model, x_m, v_m_s, rcs=10.0):
    """One scene target row on +x at the radar's height."""
    return {
        "id": identifier,
        "fluctuation_model": model,
        "position_m": [x_m, 0.0, HEIGHT_M],
        "velocity_m_s": [v_m_s, 0.0, 0.0],
        "rcs_sqm": rcs,
    }


def closed_loop_plan(pipeline):
    """Dwells 1 to 4: irregular gaps, then a default start; moved and added/removed targets."""
    epoch = pipeline["models"]["timeline"]["params"]["epoch_gps_ns"]
    duration = timeline_end_ns(pipeline)
    starts, e = [], epoch
    for gap in GAPS_NS:
        e += duration + gap
        starts.append(e)
    starts.append(e + duration)  # the default start of dwell 4
    rows = [
        [
            target(1, "swerling_0", 29.875, -1.25),
            target(2, "swerling_1", 58.25, 2.0),
            target(3, "swerling_2", 90.125, 0.5),
        ],
        [target(2, "swerling_1", 57.5, 1.0), target(3, "swerling_2", 91.0, -0.75)],
        [
            target(1, "swerling_0", 30.5, -2.5),
            target(2, "swerling_1", 57.0, 1.5),
            target(3, "swerling_2", 91.5, 0.0),
            target(4, "swerling_0", 110.25, 3.0, rcs=5.0),
        ],
        None,  # dwell 4 keeps dwell 3's targets
    ]
    plan = []
    for k, (start, targets) in enumerate(zip(starts, rows, strict=True), 1):
        plan.append(
            {
                "start": None if k == 4 else start,
                "epoch": start,
                "targets": targets,
                "anchor": start - 2_000_000 if targets is not None else 0,
            }
        )
    return plan


def replaced_chips(models, plan, k):
    """Set the last code given up to dwell k as an authored phase_code (round-trip precision)."""
    chips = None
    for dwell in plan[:k]:
        if dwell.get("chips") is not None:
            chips = dwell["chips"]
    if chips is not None:
        waveform = models["waveform"]["params"]
        models["waveform"]["params"] = {
            **{
                key: waveform[key]
                for key in ("chip_duration", "support_origin", "phase_policy")
                if key in waveform
            },
            "family": "phase_code",
            "chips": [[c.real, c.imag] for c in chips],
        }


def reference_pipeline(pipeline, plan, k):
    """The fresh pipeline of dwell k: the original with only dwell k's collection changed."""
    document = copy.deepcopy(pipeline)
    models = document["models"]
    timeline = models["timeline"]["params"]
    epoch0 = timeline["epoch_gps_ns"]
    scene = models["scene"]["params"]
    rows, anchor = scene["targets"], scene["epoch_gps_ns"]
    for dwell in plan[:k]:
        if dwell["targets"] is not None:
            rows, anchor = dwell["targets"], dwell["anchor"]
    epoch = plan[k - 1]["epoch"] if k else epoch0
    timeline["epoch_gps_ns"] = epoch
    timeline["collection_id"] += k
    offset_ids(timeline, k)
    for block in document["execution"]["blocks"]:
        block["epoch_gps_ns"] = epoch
    scene["epoch_gps_ns"] = anchor
    scene["targets"] = copy.deepcopy(rows)
    replaced_chips(models, plan, k)
    check(scene["target_capacity"] == CAPACITY, "scene capacity differs")
    check(
        models["platform"]["params"]["reference_epoch_gps_ns"] == epoch0,
        "the platform reference is not pinned in the expansion",
    )
    if "clutter" in models:
        models["clutter"]["params"]["motion_reference_epoch_gps_ns"] = epoch0
    return document


def writer_rows(directory):
    """frames.jsonl rows of one writer directory."""
    return [json.loads(line) for line in (directory / "frames.jsonl").read_text().splitlines()]


def same_directory(a, b, label):
    """Every file of writer directory a (subdirectories aside) equals b's, byte for byte."""
    files_a = sorted(p.name for p in a.iterdir() if p.is_file())
    files_b = sorted(p.name for p in b.iterdir() if p.is_file())
    check(files_a == files_b, f"{label}: files differ\n{files_a}\n{files_b}")
    check("frames.jsonl" in files_a, f"{label}: no frames.jsonl")
    for name in files_a:
        check((a / name).read_bytes() == (b / name).read_bytes(), f"{label}: {name} differs")
    return len(files_a)


def dwell_directory(out, writer, collection, k):
    """Where the closed loop wrote dwell k: the writer directory, then collection-<c_k>/."""
    base = out / writer
    return base if k == 0 else base / f"collection-{collection + k}"


def equivalence(rearm):
    """5 closed-loop dwells equal 5 fresh one-dwell runs, and the loop repeats exactly."""
    pipeline = rearm.expand(scenario(rearm.work / "unused"), "base")
    plan = closed_loop_plan(pipeline)
    compare_loop(rearm, pipeline, plan, ("raw", "detections"), "loop")

    # Negative control: a fresh dwell 1 whose clutter motion clock follows its own epoch
    # (the default) differs from the closed loop, so the pinned reference matters.
    unpinned = reference_pipeline(pipeline, plan, 1)
    del unpinned["models"]["clutter"]["params"]["motion_reference_epoch_gps_ns"]
    fresh = rearm.run(unpinned, [], "unpinned-1")
    collection = pipeline["models"]["timeline"]["params"]["collection_id"]
    loop = dwell_directory(rearm.work / "loop", "raw", collection, 1)
    check(
        (fresh / "raw" / "block-0.c64").read_bytes() != (loop / "block-0.c64").read_bytes(),
        "dwell 1 without the pinned motion reference equals the closed loop",
    )
    print("negative control: without the pinned motion reference, dwell 1 differs")


def generated(rearm):
    """The equivalence for generated PD timing.

    Fill pulses and look-back (3 dwells, the whole chain), and jittered pulse times (3 dwells,
    simulation and the raw writer only, since range-Doppler needs a uniform PRI). The fills'
    IDs follow the receive IDs in T, and the jitter is redrawn from each dwell's collection
    and transmission IDs.
    """
    document = scenario(rearm.work / "unused")
    document["radar"]["history_pulses"] = 2
    document["execution"]["work_limits"] = {"max_carriers": 1000000}
    pipeline = rearm.expand(document, "history-base")
    timing = pipeline["models"]["timeline"]["params"]["timing"]
    check(timing.get("fill_count", 0) > 0, "the history scenario expands without fill pulses")
    plan = closed_loop_plan(pipeline)[:2]
    compare_loop(rearm, pipeline, plan, ("raw", "detections"), "history", repeat=False)

    # The expansion's look-back stops 0.05 ns after the oldest fill, which jitter would move
    # across the edge; 2.5 PRIs keep every block hearing the same two earlier pulses.
    timing["jitter_bound_s"] = 2.0e-7
    timing["jitter_seed"] = 9
    timing["lookback_s"] = 2.5 / timing["prf_hz"]
    without_stages(
        pipeline,
        (
            "curf.dsp_pc_rd.",
            "curf.dsp_cfar.",
            "curf.dsp_mti.",
            "curf.dsp_beamforming.",
            "curf.dsp_cluster.",
            "curf.signal_io.detection",
        ),
    )
    compare_loop(rearm, pipeline, plan, ("raw",), "jitter", repeat=False)

    # With the look-back exactly two PRIs, whether a window hears the pulse two before it
    # depends on the sign of their jitter difference, so a redraw changes some windows'
    # history. JITTER_EDGE_SEED gives dwell 0 two history rows in every block; the
    # re-arm must be refused before anything changes, and the Session must still close.
    timing["jitter_seed"] = JITTER_EDGE_SEED
    timing["lookback_s"] = 2 / timing["prf_hz"]
    out = refused(rearm, pipeline, "jitter-edge", "transmit history", mode="refused_dwell")
    check(
        not any(p.is_dir() for p in (out / "raw").iterdir()),
        "the refused re-arm created a collection directory",
    )


def without_stages(pipeline, prefixes):
    """Drop the stages whose type starts with one of `prefixes`, and their flows."""
    stages = pipeline["stages"]
    dropped = [n for n, st in stages.items() if st["type"].startswith(prefixes)]
    for name in dropped:
        del stages[name]
    pipeline["flows"] = [
        f for f in pipeline["flows"] if not any(e.split(".")[0] in dropped for e in f)
    ]
    return pipeline


def compare_loop(rearm, pipeline, plan, writers, name, repeat=True, reference=None):
    """Run `plan` closed loop (twice when `repeat`) and compare each dwell with a fresh run.

    `reference(pipeline, plan, k)` builds dwell k's fresh pipeline (default reference_pipeline).
    """
    reference = reference or reference_pipeline
    collection = pipeline["models"]["timeline"]["params"]["collection_id"]
    loop = rearm.run(pipeline, plan, name)
    again = rearm.run(pipeline, plan, f"{name}-again") if repeat else None
    for k in range(len(plan) + 1):
        fresh = rearm.run(reference(pipeline, plan, k), [], f"{name}-fresh-{k}")
        for writer in writers:
            here = dwell_directory(loop, writer, collection, k)
            count = same_directory(here, fresh / writer, f"dwell {k} {writer}")
            if again:
                same_directory(here, dwell_directory(again, writer, collection, k), f"repeat {k}")
            rows = writer_rows(here)
            expected = PULSES // BLOCK if writer == "raw" else 1
            check(len(rows) == expected, f"dwell {k} {writer}: {len(rows)} rows")
            epoch = (
                plan[k - 1]["epoch"]
                if k
                else pipeline["models"]["timeline"]["params"]["epoch_gps_ns"]
            )
            check(
                all(r["block_header"]["epoch"]["gps_ns"] == epoch for r in rows),
                f"dwell {k} {writer}: block epochs differ from E_k",
            )
            print(f"{name} dwell {k} {writer}: {count} files byte-identical to the fresh run")
        if k:
            check(
                (dwell_directory(loop, "raw", collection, k) / "block-0.c64").read_bytes()
                != (dwell_directory(loop, "raw", collection, k - 1) / "block-0.c64").read_bytes(),
                f"dwells {k - 1} and {k} wrote the same IQ",
            )
        shutil.rmtree(fresh)
    check(
        sorted(p.name for p in (loop / "raw").iterdir() if p.is_dir())
        == sorted(f"collection-{collection + k}" for k in range(1, len(plan) + 1)),
        "closed-loop collection directories differ",
    )


def echo_peaks(directory):
    """Per pulse, the largest |IQ| in each target's echo window (delays 19.7, 39.1, 59.8)."""
    rows = sorted(writer_rows(directory), key=lambda r: r["block_header"]["window_begin"])
    iq = np.concatenate(
        [np.fromfile(directory / r["file"], np.complex64).reshape(r["shape"]) for r in rows],
        axis=1,
    )[0]
    return {
        model: np.max(np.abs(iq[:, start : start + 15]), axis=1)
        for model, start in ((0, 18), (1, 38), (2, 58))
    }


def ids(rearm):
    """Swerling 1 redraws per dwell, Swerling 2 per pulse.

    An authored RD time reference stays fixed, so tnow counts from dwell 0.
    """
    pipeline = rearm.expand(
        scenario(rearm.work / "unused", clutter=False, noise=False, static=True), "ids-base"
    )
    epoch = pipeline["models"]["timeline"]["params"]["epoch_gps_ns"]
    pipeline["stages"]["doppler"]["params"]["reference_epoch_gps_ns"] = epoch
    duration = timeline_end_ns(pipeline)
    plan = [{"start": None, "epoch": None, "targets": None, "anchor": 0} for _ in range(2)]
    collection = pipeline["models"]["timeline"]["params"]["collection_id"]
    out = rearm.run(pipeline, plan, "ids")
    peaks = [echo_peaks(dwell_directory(out, "raw", collection, k)) for k in range(3)]
    for k, dwell in enumerate(peaks):
        for model in (0, 1):
            spread = np.ptp(dwell[model]) / np.mean(dwell[model])
            check(spread < 1e-5, f"dwell {k} Swerling {model}: amplitude spread {spread:.3g}")
        spread = np.ptp(dwell[2]) / np.mean(dwell[2])
        check(spread > 0.1, f"dwell {k} Swerling 2: amplitude spread only {spread:.3g}")
        print(
            f"dwell {k}: Swerling 0/1/2 mean peaks "
            f"{[float(np.mean(dwell[m])) for m in range(3)]}, Swerling 2 spread {spread:.3f}"
        )
        tnow = writer_rows(dwell_directory(out, "detections", collection, k))[0]["tnow"]
        check(tnow == k * duration * 1e-9, f"dwell {k}: tnow {tnow}, expected {k * duration} ns")
    for a in range(3):
        for b in range(a + 1, 3):
            ratio = np.mean(peaks[a][0]) / np.mean(peaks[b][0])
            check(abs(ratio - 1) < 1e-5, f"Swerling 0 differs between dwells {a} and {b}")
            ratio = np.mean(peaks[a][1]) / np.mean(peaks[b][1])
            check(abs(ratio - 1) > 1e-3, f"Swerling 1 repeats between dwells {a} and {b}")


def code_plan(pipeline):
    """The closed-loop plan with the code replaced at dwells 1, 2 and 4."""
    plan = closed_loop_plan(pipeline)
    for k, chips in ((1, CUSTOM13), (2, P4_13), (4, BARKER13)):
        plan[k - 1]["chips"] = chips
    return plan


def codes(rearm, taper=None):
    """Replaced codes, each dwell byte-identical to a fresh phase_code run."""
    pipeline = rearm.expand(scenario(rearm.work / "unused"), "codes-base")
    waveform = pipeline["models"]["waveform"]["params"]
    check(waveform["family"] == "barker13", f"the scenario waveform is {waveform['family']}")
    name = "codes"
    if taper is not None:
        pipeline["stages"]["compress"]["params"]["range_taper"] = {"family": taper}
        name = f"codes-{taper}"
    plan = code_plan(pipeline)
    compare_loop(rearm, pipeline, plan, ("raw", "detections"), name, repeat=taper is None)
    collection = pipeline["models"]["timeline"]["params"]["collection_id"]
    loop = rearm.work / name

    # Dwell 4 is back at Barker-13: a fresh barker13 run equals it as well.
    barker = reference_pipeline(pipeline, plan, 4)
    barker["models"]["waveform"]["params"] = copy.deepcopy(waveform)
    fresh = rearm.run(barker, [], f"{name}-barker13-4")
    for writer in ("raw", "detections"):
        same_directory(
            dwell_directory(loop, writer, collection, 4),
            fresh / writer,
            f"dwell 4 {writer} against barker13",
        )
    shutil.rmtree(fresh)
    print(f"{name}: dwell 4 equals a fresh barker13 run")

    # Negative control: dwell 1 without its new code differs, so the code took effect.
    unchanged = reference_pipeline(pipeline, plan, 1)
    unchanged["models"]["waveform"]["params"] = copy.deepcopy(waveform)
    fresh = rearm.run(unchanged, [], f"{name}-barker13-1")
    for writer, file in (("raw", "block-0.c64"), ("detections", None)):
        here = dwell_directory(loop, writer, collection, 1)
        files = (
            [file]
            if file
            else sorted(p.name for p in here.iterdir() if p.is_file() and p.name != "frames.jsonl")
        )
        check(
            any((here / f).read_bytes() != (fresh / writer / f).read_bytes() for f in files),
            f"{name}: dwell 1 {writer} with Barker-13 equals the replaced code",
        )
    shutil.rmtree(fresh)
    print(f"{name}: negative control: dwell 1 keeping Barker-13 differs")
    if taper is None:
        named_base(rearm)


def named_base(rearm):
    """A named polyphase (P4, 13 chips) base code replaced by the custom code.

    The named and authored forms build the same edges and support, so each dwell equals its
    fresh run.
    """
    document = scenario(rearm.work / "unused", clutter=False)
    document["radar"]["waveform"] = {
        "family": "polyphase",
        "code": "p4",
        "chip_count": 13,
        "chip_duration": 1.0e-8,
        "support_origin": 0,
    }
    pipeline = rearm.expand(document, "p4-base")
    plan = closed_loop_plan(pipeline)[:1]
    plan[0]["chips"] = CUSTOM13
    compare_loop(rearm, pipeline, plan, ("raw", "detections"), "p4", repeat=False)


def codes_taper(rearm):
    """Replaced codes with a Hann range taper: the filter rebuild includes the taper."""
    codes(rearm, taper="hann")


def refused(rearm, pipeline, name, text, mode="refused"):
    """Run rearm_check `mode` (refused, refused_dwell, refused_restage or stray) on `pipeline`.

    rearm_check checks that rearm is refused with a message containing `text`. Return the
    output directory.
    """
    out = rearm.work / name
    document = writers_to(copy.deepcopy(pipeline), out)
    config = rearm.work / f"{name}.yaml"
    config.write_text(json.dumps(document))
    code, stdout, stderr = rearm.invoke([mode, config, rearm.context, text], name)
    check(code == 0, f"{name}: exit {code}\n{stdout}\n{stderr[-3000:]}")
    print(stdout.strip())
    return out


# Stage types that are not simulation stages: processing and writers.
PROCESSING_STAGES = (
    "curf.dsp_pc_rd.",
    "curf.dsp_cfar.",
    "curf.dsp_mti.",
    "curf.dsp_beamforming.",
    "curf.dsp_cluster.",
    "curf.signal_io.",
    "curf.simulation.io.",
)


def param_cases(rearm, pipeline, name, cases):
    """Run rearm_check params on `pipeline` with `cases`; return the output directory.

    Each case is (label, expect, entries, text): entries maps model names to their whole
    parameter objects (None for a re-arm without entries); expect is ok, not_supported or
    invalid_argument, and a refusal's message must contain text.
    """
    out = rearm.work / name
    document = writers_to(copy.deepcopy(pipeline), out)
    config = rearm.work / f"{name}.yaml"
    config.write_text(json.dumps(document))
    lines = []
    for index, (label, expect, entries, text) in enumerate(cases):
        path = "-"
        if entries is not None:
            path = rearm.work / f"{name}-entries-{index}.json"
            path.write_text(json.dumps(entries))
        lines.append(f"case {label} {expect} {path} {text}")
    cases_path = rearm.work / f"{name}.cases"
    cases_path.write_text("\n".join(lines) + "\n")
    code, stdout, stderr = rearm.invoke(["params", config, rearm.context, cases_path], name)
    check(code == 0, f"{name}: rearm_check exit {code}\n{stdout[-3000:]}\n{stderr[-3000:]}")
    print(stdout.strip())
    return out


def params(rearm):
    """Parameter entries: refused past the simulation stages, by land clutter for a carrier."""
    pipeline = rearm.expand(scenario(rearm.work / "unused"), "params-base")
    models = pipeline["models"]
    models["receiver_gain"] = {"type": "curf.simulation.receiver.gain", "params": {"gain": 1.0}}
    pipeline["stages"]["receive"]["models"]["effects"].append("receiver_gain")
    # Wide analytic patterns, whose mounting a re-arm can replace, with the receive reference H.
    for name in ("tx_antenna", "rx_antenna"):
        models[name] = {
            "type": "curf.simulation.antenna.analytic",
            "params": {
                "family": "gaussian",
                "az_beamwidth_rad": 2.0,
                "el_beamwidth_rad": 2.0,
                "power_gain": 1000.0,
            },
        }
    timeline = models["timeline"]["params"]
    timeline["nominal_rx_jones"] = [[1.0, 0.0], [0.0, 0.0]]
    carrier = {"timeline": dict(copy.deepcopy(timeline), carrier_hz=0.95 * CARRIER_HZ)}
    peak = {"timeline": dict(copy.deepcopy(timeline), peak_power_w=2.0)}
    gate = {"timeline": dict(copy.deepcopy(timeline), axis0=timeline["axis0"] + 1.0e-7)}
    half = 0.05  # half the mounting's azimuth turn, rad
    mounting = {
        name: dict(
            copy.deepcopy(models[name]["params"]),
            pattern_to_body=[math.cos(half), 0.0, 0.0, math.sin(half)],
        )
        for name in ("tx_antenna", "rx_antenna")
    }
    gain = {"receiver_gain": {"gain": 2.0}}
    # The waveform with a longer support (and, for a chirp, a wider bandwidth).
    waveform = copy.deepcopy(models["waveform"]["params"])
    for key in ("duration", "chip_duration", "bandwidth", "sigma", "step_duration_s"):
        if isinstance(waveform.get(key), (int, float)):
            waveform[key] = 1.25 * waveform[key]
    check(waveform != models["waveform"]["params"], "the waveform has no support to change")
    longer = {"waveform": waveform}

    # The closed loop: the raw writer is the first stage that does not follow parameter
    # replacement, so every entry is refused before any model takes it.
    first = next(
        n for n, st in pipeline["stages"].items() if st["type"].startswith(PROCESSING_STAGES)
    )
    check(first == "raw", f"the first processing or writer stage is {first}")
    text = "raw: re-arm params need a stage that follows parameter replacement"
    out = param_cases(
        rearm,
        pipeline,
        "params-refused",
        [
            ("carrier", "not_supported", carrier, text),
            ("mounting", "not_supported", mounting, text),
            ("gain", "not_supported", gain, text),
            ("peak_power", "not_supported", peak, text),
            ("without_entries", "ok", None, ""),
        ],
    )
    plain = rearm.run(pipeline, [{"start": None, "targets": None, "anchor": 0}], "params-plain")
    collection = timeline["collection_id"]
    for k in range(2):
        for writer in ("raw", "detections"):
            same_directory(
                dwell_directory(out, writer, collection, k),
                dwell_directory(plain, writer, collection, k),
                f"params dwell {k} {writer}",
            )
    print("parameter entries past the simulation stages are refused and change no output")

    # The simulation stages alone follow parameter replacement; land clutter refuses a new
    # carrier itself, and takes a re-arm that keeps it.
    simulation = without_stages(copy.deepcopy(pipeline), PROCESSING_STAGES)
    kept = [st["type"] for st in simulation["stages"].values()]
    check(
        all(kind.startswith("curf.simulation.stage.") for kind in kept),
        f"the simulation pipeline keeps other stages: {kept}",
    )
    param_cases(
        rearm,
        simulation,
        "params-land-clutter",
        [
            ("without_entries", "ok", None, ""),
            (
                "carrier",
                "not_supported",
                carrier,
                "clutter: land clutter is built for the carrier it was prepared with",
            ),
            (
                "range_gate",
                "not_supported",
                gate,
                "clutter: land clutter's receive span is built for the range gate it was "
                "prepared with",
            ),
            (
                "waveform_support",
                "not_supported",
                longer,
                "clutter: land clutter is built for the waveform support and bandwidth it was "
                "prepared with",
            ),
            ("peak_power", "ok", peak, ""),
            ("mounting_and_gain", "ok", dict(mounting, **gain), ""),
            ("without_entries_again", "ok", None, ""),
        ],
    )
    print(
        "land clutter refuses a new carrier, range gate or waveform support and re-arms with "
        "them kept"
    )


def sea_clutter_pipeline(rearm):
    """test_sea_clutter's polarized PD pipeline with the ocean mechanism, as a Session runs it."""
    sys.path.insert(0, str(TESTS.parent / "examples" / "common" / "pipeline"))
    sys.path.insert(0, str(TESTS / "physics_pipeline"))
    import test_sea_clutter as sea  # noqa: E402
    from test_diagonal_carriers import H  # noqa: E402

    path = sea.sea_config("rearm-sea", H, H)
    document = yaml.safe_load(path.read_text())
    shutil.rmtree(path.parent)
    execution = document["execution"]
    for setting in sea.OVERRIDES:
        key, value = setting.split("=")
        node = document
        *parents, leaf = key.split(".")
        for part in parents:
            node = node[part]
        node[leaf] = int(value)
    execution["host_memory_budget"] = 1 << 30
    return document, rearm.root / FIVE_SWERLING


def refusals(rearm):
    """Every refusal changes nothing; sea clutter is refused up front; a phase error re-arms."""
    pipeline = rearm.expand(scenario(rearm.work / "unused"), "base")
    plan = closed_loop_plan(pipeline)[:2]
    plan[0]["chips"] = CUSTOM13
    collection = pipeline["models"]["timeline"]["params"]["collection_id"]
    blocker = rearm.work / "refusals" / "raw" / f"collection-{collection + 1}"
    with_refusals = rearm.run(pipeline, plan, "refusals", "refusals", [CAPACITY, blocker])
    without = rearm.run(pipeline, plan, "plain")
    for k in range(len(plan) + 1):
        for writer in ("raw", "detections"):
            same_directory(
                dwell_directory(with_refusals, writer, collection, k),
                dwell_directory(without, writer, collection, k),
                f"refusals dwell {k} {writer}",
            )
    print("the refused calls changed no output")

    # An LFM pulsed waveform has no chips: replacing them is not supported, and the next
    # dwell equals one re-armed without that call.
    document = scenario(rearm.work / "unused", clutter=False)
    document["radar"]["waveform"] = {"family": "lfm", "duration": 1.3e-7, "bandwidth": 5.0e7}
    lfm = rearm.expand(document, "lfm-base")
    out = refused(
        rearm,
        lfm,
        "lfm-chips",
        "waveform: chip replacement needs a phase-coded",
        mode="refused_chips",
    )
    plain = rearm.run(lfm, [{"start": None, "targets": None, "anchor": 0}], "lfm-plain")
    lfm_collection = lfm["models"]["timeline"]["params"]["collection_id"]
    for k in range(2):
        for writer in ("raw", "detections"):
            same_directory(
                dwell_directory(out, writer, lfm_collection, k),
                dwell_directory(plain, writer, lfm_collection, k),
                f"lfm dwell {k} {writer}",
            )
    print("the refused LFM chips changed no output")

    # A restage (the configured dwell staged again) of a pipeline with the raw and detection
    # writers: a writer refuses it after the timeline has staged it, and the two dwells after
    # it equal a run without that call.
    out = refused(
        rearm, pipeline, "restage-writers", "does not support restage", mode="refused_restage"
    )
    plain = rearm.run(pipeline, [{"start": None, "targets": None, "anchor": 0}], "restage-plain")
    for k in range(2):
        for writer in ("raw", "detections"):
            same_directory(
                dwell_directory(out, writer, collection, k),
                dwell_directory(plain, writer, collection, k),
                f"refused restage dwell {k} {writer}",
            )
    print("the refused restage changed no output")

    # A writer that cannot create its collection directory fails in apply: the fault is
    # latched, so push, step and re-arm all return it.
    out = rearm.run(
        pipeline, plan, "apply-fault", "apply_fault", [rearm.work / "apply-fault" / "raw"]
    )
    (out / "raw").chmod(0o755)

    # A block pushed twice in one dwell (simulation stages only, no writers).
    stray = without_stages(
        copy.deepcopy(pipeline),
        (
            "curf.dsp_pc_rd.",
            "curf.dsp_cfar.",
            "curf.dsp_mti.",
            "curf.dsp_beamforming.",
            "curf.dsp_cluster.",
            "curf.signal_io.",
            "curf.simulation.io.",
        ),
    )
    refused(rearm, stray, "stray", "pushed exactly once", mode="stray")

    # A receiver phase-error effect keyed by the configured transmission IDs follows the
    # timeline's IDs: each dwell equals a fresh run whose effect lists that dwell's IDs.
    phase = copy.deepcopy(pipeline)
    timing = phase["models"]["timeline"]["params"]["timing"]
    largest = (
        timing["first_transmission_id"] + timing["pulse_count"] + timing.get("fill_count", 0) - 1
    )
    phase["models"]["phase_error"] = {
        "type": "curf.simulation.receiver.phase_error",
        "params": {
            "mode": "polynomial",
            "first_transmission_id": timing["first_transmission_id"],
            "transmission_count": timing["pulse_count"],
            "quadratic_rad": 0.1,
        },
    }
    phase["stages"]["receive"]["models"]["effects"].append("phase_error")

    def phase_reference(document, steps, k):
        fresh = reference_pipeline(document, steps, k)
        fresh["models"]["phase_error"]["params"]["first_transmission_id"] += k * largest
        return fresh

    compare_loop(
        rearm,
        phase,
        closed_loop_plan(phase)[:2],
        ("raw", "detections"),
        "phase-error",
        repeat=False,
        reference=phase_reference,
    )

    document, context = sea_clutter_pipeline(rearm)
    names = [
        n
        for n, m in document["models"].items()
        if m["type"].startswith(("curf.sea_clutter.", "curf.ocean_surface."))
    ]
    check(names, "the sea-clutter pipeline has no sea model")
    saved = rearm.context
    rearm.context = context
    try:
        out = rearm.work / "sea"
        document = writers_to(document, out)
        config = rearm.work / "sea.yaml"
        config.write_text(json.dumps(document))
        code, stdout, stderr = rearm.invoke(
            ["refused", config, context, "does not support re-arm"], "sea"
        )
        check(code == 0, f"sea: exit {code}\n{stdout}\n{stderr[-3000:]}")
        check(
            any(f"{n} does not support re-arm" in stdout for n in names),
            f"sea refusal names no sea model: {stdout}",
        )
        print(stdout.strip())
    finally:
        rearm.context = saved


# Bodies of the motions mode: model name, entity, whether sampled, body-frame target offset.
BODIES = (
    ("kinematics_b0", 20, True, [0.5, 0.25, 0.0]),
    ("kinematics_b1", 21, True, [-0.75, 0.0, 0.5]),
    ("kinematics_linear", 22, False, [0.0, 0.0, 0.0]),
)


def knots(epoch, t0, t1, count, start, velocity, attitudes=False, spin=0.0):
    """Sampled knots from t0 to t1 s after `epoch`, with optional attitudes (a turning yaw)."""
    times = [t0 + (t1 - t0) * i / (count - 1) for i in range(count)]
    rows = {
        "epoch_gps_ns": epoch,
        "times_s": times,
        "positions_m": [
            [start[j] + velocity[j] * t + (0.5 * t * t if j == 1 else 0.0) for j in range(3)]
            for t in times
        ],
    }
    if attitudes:
        rows["attitudes"] = [
            [math.cos(spin * t / 2 + 0.1), 0.0, 0.0, math.sin(spin * t / 2 + 0.1)] for t in times
        ]
    return rows


def motion_knots(epoch, span_s, count, variant):
    """Knots of the platform and both sampled bodies covering [epoch - 1 ms, epoch + span_s]."""
    t0, t1 = -1.0e-3, span_s
    shift = 0.25 * variant
    return {
        "platform": knots(epoch, t0, t1, count, [0.0, 0.0, HEIGHT_M], [0.5 + shift, 0.0, 0.0]),
        "kinematics_b0": knots(
            epoch, t0, t1, count, [30.0 + shift, 1.0, HEIGHT_M], [-3.0, 0.5, 0.0]
        ),
        "kinematics_b1": knots(
            epoch,
            t0,
            t1,
            count,
            [58.0 - shift, -2.0, HEIGHT_M],
            [2.5, 0.0, 0.0],
            attitudes=True,
            spin=4.0 + variant,
        ),
    }


def motion_target(identifier, model, offset):
    """A scene row in its body's frame."""
    return {
        "id": identifier,
        "fluctuation_model": model,
        "position_m": list(offset),
        "velocity_m_s": [0.0, 0.0, 0.0],
        "rcs_sqm": 10.0,
    }


def motion_pipeline(rearm):
    """The PD pipeline of the motions mode, with its dwell-0 knots."""
    pipeline = rearm.expand(scenario(rearm.work / "unused", clutter=False), "motions-base")
    models = pipeline["models"]
    epoch = models["timeline"]["params"]["epoch_gps_ns"]
    span = timeline_end_ns(pipeline) * 1e-9 + 1.0e-3
    initial = motion_knots(epoch, span, 6, 0)
    for name, entity in (("platform", 1), ("kinematics_b0", 20), ("kinematics_b1", 21)):
        models[name] = {
            "type": "curf.simulation.platform.sampled",
            "params": {"entity_id": entity, "knot_capacity": 9, **initial[name]},
        }
    models["kinematics_linear"] = {
        "type": "curf.simulation.platform.linear",
        "params": {
            "entity_id": 22,
            "reference_epoch_gps_ns": epoch,
            "position_m": [90.0, 0.5, HEIGHT_M],
            "velocity_m_s": [0.5, 0.0, 0.0],
        },
    }
    scene = models["scene"]
    scene["params"]["targets"] = [
        {**motion_target(i + 1, model, BODIES[i][3]), "kinematics_entity": BODIES[i][1]}
        for i, model in enumerate(SWERLING)
    ]
    scene["models"] = {"kinematics": [name for name, _, _, _ in BODIES]}
    return pipeline


def motion_plan(pipeline):
    """Dwells 1 to 3: new knots (9, then 4 covering dwells 2 and 3), then none."""
    epoch = pipeline["models"]["timeline"]["params"]["epoch_gps_ns"]
    duration = timeline_end_ns(pipeline)
    starts = [epoch + duration + 3_000_000]
    starts.append(starts[0] + duration + 1_250_000)
    starts.append(starts[1] + duration)  # dwell 3: the default start
    span = duration * 1e-9 + 1.0e-3
    return [
        {
            "start": starts[0],
            "epoch": starts[0],
            "targets": None,
            "anchor": 0,
            "motions": motion_knots(starts[0], span, 9, 1),
        },
        {
            "start": starts[1],
            "epoch": starts[1],
            "targets": None,
            "anchor": 0,
            "motions": motion_knots(starts[1], (starts[2] - starts[1]) * 1e-9 + span, 4, 2),
        },
        {"start": None, "epoch": starts[2], "targets": None, "anchor": 0},
    ]


def motion_reference(pipeline, plan, k):
    """Dwell k's fresh pipeline: its collection and the latest knots."""
    document = copy.deepcopy(pipeline)
    models = document["models"]
    timeline = models["timeline"]["params"]
    epoch = plan[k - 1]["epoch"] if k else timeline["epoch_gps_ns"]
    timeline["epoch_gps_ns"] = epoch
    timeline["collection_id"] += k
    offset_ids(timeline, k)
    for block in document["execution"]["blocks"]:
        block["epoch_gps_ns"] = epoch
    replaced_motions(models, plan, k)
    return document


def replaced_motions(models, plan, k):
    """Set every motion model's latest knots given up to dwell k."""
    for dwell in plan[:k]:
        for name, rows in dwell.get("motions", {}).items():
            params = models[name]["params"]
            for key in ("velocities_m_s", "attitudes"):
                params.pop(key, None)
            params.update(copy.deepcopy(rows))


def motions(rearm):
    """Re-armed knots equal fresh runs with those knots; refused motion updates change nothing."""
    pipeline = motion_pipeline(rearm)
    plan = motion_plan(pipeline)
    compare_loop(
        rearm, pipeline, plan, ("raw", "detections"), "motions", reference=motion_reference
    )

    # Negative control: dwell 1 re-armed without the new knots fails (outside coverage).
    stale = copy.deepcopy(plan[:1])
    del stale[0]["motions"]
    out = rearm.work / "stale"
    document = writers_to(copy.deepcopy(pipeline), out)
    (rearm.work / "stale.yaml").write_text(json.dumps(document))
    (rearm.work / "stale.plan").write_text(plan_text(stale))
    code, stdout, stderr = rearm.invoke(
        ["run", rearm.work / "stale.yaml", rearm.context, rearm.work / "stale.plan"], "stale"
    )
    check(code != 0 and "outside coverage" in stdout + stderr, "dwell 1 ran on stale knots")
    print("negative control: without new knots dwell 1 is outside the knots and fails")

    two = plan[:2]
    with_refusals = rearm.run(pipeline, two, "motion-refusals", "motion_refusals")
    without = rearm.run(pipeline, two, "motion-plain")
    collection = pipeline["models"]["timeline"]["params"]["collection_id"]
    for k in range(len(two) + 1):
        for writer in ("raw", "detections"):
            same_directory(
                dwell_directory(with_refusals, writer, collection, k),
                dwell_directory(without, writer, collection, k),
                f"motion refusals dwell {k} {writer}",
            )
    print("the refused motion updates changed no output")


def at_dwell(pipeline, collections, epoch, offset=0, explicit=0):
    """Return `pipeline` set up for a later collection.

    collection_id + `collections`, the timeline and block epochs at `epoch`,
    transmission_id_offset `offset` (when nonzero), and the IDs moved by `explicit`.
    """
    document = copy.deepcopy(pipeline)
    timeline = document["models"]["timeline"]["params"]
    timeline["collection_id"] += collections
    timeline["epoch_gps_ns"] = epoch
    for block in document["execution"]["blocks"]:
        block["epoch_gps_ns"] = epoch
    if offset:
        timeline["transmission_id_offset"] = offset
    if explicit:
        timing = timeline["timing"]
        timing["first_transmission_id"] += explicit
    return document


def offset_case(rearm, pipeline, writers, name):
    """The id_offset equivalences for one pipeline (generated IDs)."""
    timeline = pipeline["models"]["timeline"]["params"]
    timing = timeline["timing"]
    largest = (
        timing["first_transmission_id"] + timing["pulse_count"] + timing.get("fill_count", 0) - 1
    )
    collection, epoch = timeline["collection_id"], timeline["epoch_gps_ns"]
    duration = timeline_end_ns(pipeline)
    default = {"start": None, "targets": None, "anchor": 0}

    rearmed = rearm.run(pipeline, [default, default], f"{name}-rearmed")
    once = rearm.run(
        at_dwell(pipeline, 1, epoch + duration, offset=largest), [default], f"{name}-offset-1"
    )
    fresh = rearm.run(
        at_dwell(pipeline, 2, epoch + 2 * duration, offset=2 * largest), [], f"{name}-offset-2"
    )
    for writer in writers:
        here = dwell_directory(rearmed, writer, collection, 2)
        same_directory(
            here, dwell_directory(once, writer, collection + 1, 1), f"{name} (a) {writer}"
        )
        same_directory(here, fresh / writer, f"{name} (a) {writer} fresh")
    print(f"{name}: dwell 2 == offset M re-armed once == offset 2M, byte for byte")

    arbitrary = rearm.run(at_dwell(pipeline, 0, epoch, offset=100), [default], f"{name}-offset-100")
    moved = rearm.run(at_dwell(pipeline, 0, epoch, explicit=100), [], f"{name}-ids-100")
    moved_next = rearm.run(
        at_dwell(pipeline, 1, epoch + duration, explicit=100 + largest), [], f"{name}-ids-100-m"
    )
    plain = rearm.run(pipeline, [], f"{name}-offset-0")
    for writer in writers:
        same_directory(
            dwell_directory(arbitrary, writer, collection, 0),
            moved / writer,
            f"{name} (b) {writer}",
        )
        same_directory(
            dwell_directory(arbitrary, writer, collection, 1),
            moved_next / writer,
            f"{name} (c) {writer}",
        )
    check(
        (arbitrary / "raw" / "block-0.c64").read_bytes()
        != (plain / "raw" / "block-0.c64").read_bytes(),
        f"{name}: offset 100 wrote the IQ of offset 0",
    )
    print(f"{name}: offset 100 == IDs + 100; its re-arm == IDs + 100 + M; offset 0 differs")
    for directory in (rearmed, once, fresh, arbitrary, moved, moved_next, plain):
        shutil.rmtree(directory)


def id_offset(rearm):
    """transmission_id_offset continues a sequence configured at a later dwell."""
    pipeline = rearm.expand(scenario(rearm.work / "unused", clutter=False), "offset-base")
    offset_case(rearm, pipeline, ("raw", "detections"), "plain")

    document = scenario(rearm.work / "unused", clutter=False)
    document["radar"]["history_pulses"] = 2
    document["execution"]["work_limits"] = {"max_carriers": 1000000}
    history = rearm.expand(document, "offset-history-base")
    check(history["models"]["timeline"]["params"]["timing"].get("fill_count", 0) > 0, "no fills")
    offset_case(rearm, history, ("raw", "detections"), "history")

    jitter = copy.deepcopy(pipeline)
    timing = jitter["models"]["timeline"]["params"]["timing"]
    timing["jitter_bound_s"] = 2.0e-7
    timing["jitter_seed"] = 9
    without_stages(
        jitter,
        (
            "curf.dsp_pc_rd.",
            "curf.dsp_cfar.",
            "curf.dsp_mti.",
            "curf.dsp_beamforming.",
            "curf.dsp_cluster.",
            "curf.signal_io.detection",
        ),
    )
    offset_case(rearm, jitter, ("raw",), "jitter")


# The trajectories mode: (id, Swerling model, start x m, x velocity m/s, x acceleration m/s^2,
# lateral swing amplitude m) of each target the dwells may carry.
TRAJECTORY_TARGETS = (
    (1, "swerling_0", 29.875, -1.25, 3.0, 0.5),
    (2, "swerling_1", 58.25, 2.0, -4.0, 1.0),
    (3, "swerling_2", 90.125, 0.5, 1.5, 0.25),
    (4, "swerling_0", 110.25, 3.0, -2.0, 0.75),
    (5, "swerling_2", 44.5, -0.75, 5.0, 0.125),
)
KNOT_CAPACITY = 12


def trajectory_rows(identifiers, epoch, span_s, count, authored):
    """Knots on [epoch - 1 ms, epoch + span_s] for the targets `identifiers`.

    Each target accelerates along x and swings sinusoidally in y; with `authored` each row
    carries its analytic velocities, else the scene derives them.
    """
    t0, t1 = -1.0e-3, span_s
    times = [t0 + (t1 - t0) * i / (count - 1) for i in range(count)]
    rows = []
    for identifier, model, x0, v, a, swing in TRAJECTORY_TARGETS:
        if identifier not in identifiers:
            continue
        row = {
            "id": identifier,
            "fluctuation_model": model,
            "rcs_sqm": 10.0,
            "positions_m": [
                [x0 + v * t + 0.5 * a * t * t, swing * math.sin(40.0 * t), HEIGHT_M] for t in times
            ],
        }
        if authored:
            row["velocities_m_s"] = [
                [v + a * t, 40.0 * swing * math.cos(40.0 * t), 0.0] for t in times
            ]
        rows.append(row)
    return {"epoch_gps_ns": epoch, "times_s": times}, rows


def trajectory_params(knots, rows):
    """The scene parameters of a trajectory scene with `knots` and `rows`."""
    return {
        "target_capacity": CAPACITY,
        "trajectory": {**knots, "knot_capacity": KNOT_CAPACITY, "targets": copy.deepcopy(rows)},
    }


def trajectory_pipeline(rearm):
    """The PD pipeline of the trajectories mode, with its dwell-0 knots."""
    pipeline = rearm.expand(scenario(rearm.work / "unused", clutter=False), "trajectory-base")
    models = pipeline["models"]
    epoch = models["timeline"]["params"]["epoch_gps_ns"]
    span = timeline_end_ns(pipeline) * 1e-9 + 1.0e-3
    knots, rows = trajectory_rows((1, 2, 3), epoch, span, 8, False)
    models["scene"]["params"] = trajectory_params(knots, rows)
    return pipeline


def trajectory_plan(pipeline, updates):
    """Dwells 1 to len(updates) + 1 after irregular gaps, the last one at the default start.

    updates[k] is (target IDs, knot count, authored velocities, dwells covered) of dwell
    k + 1; the last dwell keeps the last update's knots.
    """
    epoch = pipeline["models"]["timeline"]["params"]["epoch_gps_ns"]
    duration = timeline_end_ns(pipeline)
    starts, e = [], epoch
    for gap in GAPS_NS[: len(updates)]:
        e += duration + gap
        starts.append(e)
    starts.append(e + duration)  # the default start
    span = duration * 1e-9 + 1.0e-3
    plan = []
    for k, start in enumerate(starts):
        dwell = {"start": None if k == len(updates) else start, "epoch": start, "anchor": 0}
        if k < len(updates):
            identifiers, count, authored, covered = updates[k]
            reach = (starts[k + covered - 1] - start) * 1e-9 + span
            knots, rows = trajectory_rows(identifiers, start, reach, count, authored)
            dwell["targets"], dwell["trajectory"] = rows, knots
        else:
            dwell["targets"] = None
        plan.append(dwell)
    return plan


def trajectory_reference(pipeline, plan, k):
    """Dwell k's fresh pipeline: its collection and the latest trajectory."""
    document = copy.deepcopy(pipeline)
    models = document["models"]
    timeline = models["timeline"]["params"]
    epoch = plan[k - 1]["epoch"] if k else timeline["epoch_gps_ns"]
    timeline["epoch_gps_ns"] = epoch
    timeline["collection_id"] += k
    offset_ids(timeline, k)
    for block in document["execution"]["blocks"]:
        block["epoch_gps_ns"] = epoch
    for dwell in plan[:k]:
        if dwell.get("trajectory") is not None:
            models["scene"]["params"] = trajectory_params(dwell["trajectory"], dwell["targets"])
    return document


def sampled_body_pipeline(pipeline):
    """The trajectory pipeline's dwell-0 knots as one sampled body per target."""
    document = copy.deepcopy(pipeline)
    models = document["models"]
    trajectory = models["scene"]["params"]["trajectory"]
    names = []
    rows = []
    for i, row in enumerate(trajectory["targets"]):
        name = f"body_{row['id']}"
        params = {
            "entity_id": 100 + i,
            "epoch_gps_ns": trajectory["epoch_gps_ns"],
            "times_s": trajectory["times_s"],
            "positions_m": row["positions_m"],
        }
        if "velocities_m_s" in row:
            params["velocities_m_s"] = row["velocities_m_s"]
        models[name] = {"type": "curf.simulation.platform.sampled", "params": params}
        names.append(name)
        rows.append(
            {
                "id": row["id"],
                "fluctuation_model": row["fluctuation_model"],
                "rcs_sqm": row["rcs_sqm"],
                "position_m": [0.0, 0.0, 0.0],
                "kinematics_entity": 100 + i,
            }
        )
    models["scene"]["params"] = {"target_capacity": CAPACITY, "targets": rows}
    models["scene"]["models"] = {"kinematics": names}
    return document


def curf_run(rearm, pipeline, name):
    """Run `pipeline` once with curf-run from YAML; return its output directory."""
    out = rearm.work / name
    document = writers_to(copy.deepcopy(pipeline), out)
    # curf-run runs one block slot without the queued executor's settings.
    for key in ("host_memory_budget", "blocks_in_flight", "cuda_graphs"):
        document["execution"].pop(key, None)
    config = rearm.work / f"{name}.yaml"
    config.write_text(yaml.safe_dump(document, sort_keys=False))
    code, stderr = rearm.runner.run(config, name)
    check(code == 0, f"{name}: curf-run exit {code}\n{stderr[-3000:]}")
    return out


def raw_iq_agrees(ours, bodies, tolerance, label):
    """Whether raw IQ `ours` matches `bodies` under the selected comparison; prints the result.

    Byte equality, or with `tolerance` the largest |difference| within 1e-6 of the peak |IQ|.
    """
    check(ours.shape == bodies.shape, "the raw IQ shapes differ")
    difference = np.abs(ours - bodies)
    peak = float(np.max(np.abs(bodies)))
    largest = float(np.max(difference))
    nonzero = np.abs(bodies) > 0
    relative = float(np.max(difference[nonzero] / np.abs(bodies[nonzero])))
    print(
        f"{label}: {ours.size} samples, "
        f"{int(np.count_nonzero(difference))} differ, max |diff| {largest:.3g} "
        f"(peak |IQ| {peak:.3g}), max relative {relative:.3g}"
        + (" (byte-identical)" if largest == 0 else "")
    )
    if tolerance:
        return largest <= 1e-6 * peak
    return ours.tobytes() == bodies.tobytes()


def sampled_body_comparison(rearm, pipeline, controls=False):
    """The pipeline's dwell-0 knots through curf-run, as trajectories and as sampled bodies.

    Both routes run the same knot search and Hermite arithmetic, without FMA contraction on
    x86-64, so there the raw IQ is compared byte for byte; elsewhere, or with
    --tolerance-comparison, within 1e-6 of the peak. With `controls`, one sample moved by
    2e-6 of the peak must be reported, and one moved by 0.5e-6 of the peak accepted under
    the tolerance (reported under byte equality).
    """
    ours = cpi.raw_iq(curf_run(rearm, pipeline, "trajectory-cli"))
    bodies = cpi.raw_iq(curf_run(rearm, sampled_body_pipeline(pipeline), "bodies-cli"))
    tolerance = rearm.tolerance or platform.machine() not in ("x86_64", "AMD64")
    rearm.comparisons.append("tolerance" if tolerance else "byte equality")
    print(
        "comparison of the sampled-body route: "
        + ("tolerance 1e-6 of the peak |IQ|" if tolerance else "byte equality")
    )
    check(
        raw_iq_agrees(ours, bodies, tolerance, "raw IQ, trajectory vs sampled bodies"),
        "the trajectory IQ differs from the sampled-body route"
        if tolerance
        else "the trajectory IQ is not byte-identical to the sampled-body route",
    )
    if not controls:
        return
    peak = float(np.max(np.abs(bodies)))
    index = np.unravel_index(int(np.argmax(np.abs(bodies))), bodies.shape)
    beyond = ours.copy()
    beyond[index] += 2e-6 * peak
    check(
        not raw_iq_agrees(beyond, bodies, tolerance, "negative control: one sample moved by 2e-6"),
        "the comparison accepted a sample moved by 2e-6 of the peak",
    )
    within = ours.copy()
    within[index] += 0.5e-6 * peak
    check(
        raw_iq_agrees(within, bodies, tolerance, "control: one sample moved by 0.5e-6")
        == tolerance,
        "a sample moved by 0.5e-6 of the peak was "
        + ("refused by the tolerance" if tolerance else "accepted by byte equality"),
    )


def trajectory_bodies(rearm):
    """The sampled-body comparison of ``trajectories`` alone, with its controls."""
    sampled_body_comparison(rearm, trajectory_pipeline(rearm), controls=True)


def trajectories(rearm):
    """Re-armed trajectories equal fresh runs; refusals change nothing; agree with bodies."""
    pipeline = trajectory_pipeline(rearm)
    # Five targets on 12 derived-velocity knots, then two with authored velocities on 4
    # knots covering dwells 2 and 3, then no update.
    plan = trajectory_plan(
        pipeline, [((1, 2, 3, 4, 5), KNOT_CAPACITY, False, 1), ((2, 5), 4, True, 2)]
    )
    compare_loop(
        rearm,
        pipeline,
        plan,
        ("raw", "detections"),
        "trajectories",
        reference=trajectory_reference,
    )
    # No targets, then three again. A re-arm to an empty scene changes the captured graphs'
    # topology, which a CUDA graph update refuses for plain targets as well, so this loop
    # runs without CUDA graphs.
    ungraphed = copy.deepcopy(pipeline)
    ungraphed["execution"]["cuda_graphs"] = False
    empty_plan = trajectory_plan(ungraphed, [((), 3, False, 1), ((1, 3, 4), 6, True, 2)])
    compare_loop(
        rearm,
        ungraphed,
        empty_plan,
        ("raw", "detections"),
        "trajectories-empty",
        repeat=False,
        reference=trajectory_reference,
    )

    # Negative control: dwell 1 re-armed without new knots fails (outside coverage).
    stale = [{"start": plan[0]["start"], "epoch": plan[0]["epoch"], "targets": None, "anchor": 0}]
    out = rearm.work / "trajectory-stale"
    document = writers_to(copy.deepcopy(pipeline), out)
    (rearm.work / "trajectory-stale.yaml").write_text(json.dumps(document))
    (rearm.work / "trajectory-stale.plan").write_text(plan_text(stale))
    code, stdout, stderr = rearm.invoke(
        [
            "run",
            rearm.work / "trajectory-stale.yaml",
            rearm.context,
            rearm.work / "trajectory-stale.plan",
        ],
        "trajectory-stale",
    )
    check(
        code != 0 and "point scene trajectory query is outside coverage" in stdout + stderr,
        "dwell 1 ran on stale trajectory knots",
    )
    print("negative control: without new knots dwell 1 is outside the knots and fails")

    two = plan[:2]
    with_refusals = rearm.run(pipeline, two, "trajectory-refusals", "trajectory_refusals")
    without = rearm.run(pipeline, two, "trajectory-plain")
    collection = pipeline["models"]["timeline"]["params"]["collection_id"]
    for k in range(len(two) + 1):
        for writer in ("raw", "detections"):
            same_directory(
                dwell_directory(with_refusals, writer, collection, k),
                dwell_directory(without, writer, collection, k),
                f"trajectory refusals dwell {k} {writer}",
            )
    print("the refused trajectory updates changed no output")

    plain = rearm.expand(scenario(rearm.work / "unused", clutter=False), "plain-scene-base")
    refused(
        rearm,
        plain,
        "plain-trajectory",
        "scene: point scene has no trajectory",
        mode="refused_trajectory",
    )

    sampled_body_comparison(rearm, pipeline)

    # A re-arm carrying a trajectory whose apply fails (the writer cannot create its
    # collection directory) latches the fault: push, step and a second re-arm return it.
    out = rearm.run(
        pipeline,
        plan[:1],
        "trajectory-apply-fault",
        "apply_fault",
        [rearm.work / "trajectory-apply-fault" / "raw"],
    )
    (out / "raw").chmod(0o755)
    print("a trajectory re-arm whose apply fails is latched as the run fault")


def combined_pipeline(rearm):
    """The trajectory pipeline with a sampled platform (knot_capacity 9) and Barker-13."""
    pipeline = trajectory_pipeline(rearm)
    models = pipeline["models"]
    check(
        models["waveform"]["params"]["family"] == "barker13",
        f"the scenario waveform is {models['waveform']['params']['family']}",
    )
    epoch = models["timeline"]["params"]["epoch_gps_ns"]
    span = timeline_end_ns(pipeline) * 1e-9 + 1.0e-3
    models["platform"] = {
        "type": "curf.simulation.platform.sampled",
        "params": {
            "entity_id": 1,
            "knot_capacity": 9,
            **motion_knots(epoch, span, 6, 0)["platform"],
        },
    }
    return pipeline


def combined_reference(pipeline, plan, k):
    """Dwell k's fresh pipeline: its collection, trajectory, platform knots and code."""
    document = trajectory_reference(pipeline, plan, k)
    models = document["models"]
    replaced_motions(models, plan, k)
    replaced_chips(models, plan, k)
    return document


def combined(rearm):
    """One re-arm carrying a trajectory, platform knots and chips together.

    Each dwell equals a fresh run configured with all three; a re-arm in which exactly one of
    the three is invalid is refused and applies none of them.
    """
    pipeline = combined_pipeline(rearm)
    plan = trajectory_plan(
        pipeline, [((1, 2, 3, 4, 5), KNOT_CAPACITY, False, 1), ((2, 5), 4, True, 2)]
    )
    duration = timeline_end_ns(pipeline)
    span = duration * 1e-9 + 1.0e-3
    plan[0]["motions"] = {"platform": motion_knots(plan[0]["epoch"], span, 9, 1)["platform"]}
    plan[0]["chips"] = CUSTOM13
    reach = (plan[2]["epoch"] - plan[1]["epoch"]) * 1e-9 + span
    plan[1]["motions"] = {"platform": motion_knots(plan[1]["epoch"], reach, 4, 2)["platform"]}
    plan[1]["chips"] = P4_13
    compare_loop(
        rearm,
        pipeline,
        plan,
        ("raw", "detections"),
        "combined",
        repeat=False,
        reference=combined_reference,
    )

    # The refusals come before dwell 3, which keeps dwell 2's knots and code.
    with_refusals = rearm.run(pipeline, plan, "combined-refusals", "combined_refusals")
    without = rearm.run(pipeline, plan, "combined-plain")
    collection = pipeline["models"]["timeline"]["params"]["collection_id"]
    for k in range(len(plan) + 1):
        for writer in ("raw", "detections"):
            same_directory(
                dwell_directory(with_refusals, writer, collection, k),
                dwell_directory(without, writer, collection, k),
                f"combined refusals dwell {k} {writer}",
            )
    print("a refusal in any one of trajectory, motions and chips applied none of them")


def main():
    """Run the re-arm check named by the mode argument against the installed SDK."""
    arguments = sys.argv[1:]
    tolerance = "--tolerance-comparison" in arguments
    arguments = [a for a in arguments if a != "--tolerance-comparison"]
    if len(arguments) != 3:
        sys.exit(__doc__)
    sdk, root, mode = Path(arguments[0]).resolve(), Path(arguments[1]).resolve(), arguments[2]
    work = root / cpi.EXAMPLE_OUTPUT / "rearm" / f"{mode}-{os.getpid()}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    rearm = Rearm(sdk, root, work, tolerance)
    modes = {
        "equivalence": equivalence,
        "generated": generated,
        "ids": ids,
        "codes": codes,
        "codes_taper": codes_taper,
        "refusals": refusals,
        "params": params,
        "motions": motions,
        "trajectories": trajectories,
        "trajectory_bodies": trajectory_bodies,
        "combined": combined,
        "id_offset": id_offset,
    }
    modes[mode](rearm)
    if tolerance:
        check(
            rearm.comparisons and set(rearm.comparisons) == {"tolerance"},
            f"--tolerance-comparison was given, but the comparisons run were {rearm.comparisons}",
        )
    shutil.rmtree(work)
    print(f"{mode}: passed")


if __name__ == "__main__":
    main()
