# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Run dwell-timing sweep points: scenario -> expanded simulation-only pipeline ->
dwell_bench (Session, raw IQ to an in-process consumer). Run from the checkout root
inside the development container, with the GPU mask set by the caller.

    python examples/simulation/pipelines/dwell-timing/sweep.py --sdk SDK --bench BIN \
        --run NAME --plan PLAN

Each point writes its scenario, pipeline and result under
data/output/NAME/<point>/, and every result is appended to data/output/NAME/results.jsonl.

The CPI plans (``cpi``, ``cpi-probe``) time one CPI per process instead: the scenario's
timeline is one CPI of ``cpi`` pulses in blocks of ``block``. Each repeat runs two bench
processes:
- the processing pipeline (PC, RD and CFAR, no writers), pulling the CFAR map from the
  CPI's last block (``--map cfar.frame_out``): the CPI time, the host wall time and the
  map delay after the last block's IQ;
- the simulation-only pipeline over the same CPI: its time to the last block's IQ is the
  synthesis time, and the rest of the CPI time is processing.
The point's row holds the median of each quantity over ``--repeats`` repeats. The
``cpi-open`` plan times the closed-loop plan's points this way, for comparison.

The closed-loop plans (``closed-loop``, ``closed-loop-probe``) keep one prepared Session for
many CPIs: each repeat is one bench process (``--closed-loop``) that runs
``--warm`` dwells and then ``--dwells`` timed dwells back to back. Before each dwell after
the first it re-arms the Session with the next start time, moved targets and, every other
dwell, a new 13-chip code; then it pushes the CPI and pulls its map. The point's row holds the
median over the repeats of each dwell statistic (re-arm host time, dwell time from the
re-arm call to the map, dwell rate). With ``--open-loop RUN`` (a ``cpi-open`` run), each row
also carries the matching one-CPI-per-process figures.

The ``verify`` plan is the closed loop's check at the benchmark's
configuration: 5 dwells closed loop and 5 fresh sessions, one per dwell, each configured
with that dwell's start time, targets, code and IDs (``scenarios.fresh_dwell``); every map
(the four CFAR tensors) must be byte-identical to its fresh run's, consecutive dwells must
differ, and a fresh dwell 1 keeping the configured code (a negative control) must differ.
"""

import argparse
import copy
import itertools
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scenarios as sc  # noqa: E402

BASE = {"pulses": 64, "chip_s": 25e-9, "targets": 10, "patches": 100_000}
PLANS = {
    "probe": [dict(BASE)],
    # One axis at a time around BASE.
    "axes": [
        *({**BASE, "pulses": p} for p in (16, 32, 64, 128, 256, 512)),
        *({**BASE, "chip_s": c} for c in (10e-9, 25e-9, 50e-9, 100e-9, 200e-9)),
        *({**BASE, "targets": t} for t in (0, 1, 10, 100, 1000, 3000)),
        *({**BASE, "patches": n} for n in (0, 10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000)),
    ],
    # Clutter x pulses at each chip size, targets fixed.
    "grid": [
        {"pulses": p, "chip_s": c, "targets": 100, "patches": n}
        for c, p, n in itertools.product(
            (10e-9, 25e-9, 50e-9, 100e-9, 200e-9), (16, 64, 256), (0, 10_000, 100_000, 1_000_000)
        )
    ],
    # Code length (P4 polyphase) at fixed chip size, and LFM of the same length/bandwidth.
    "chips": [
        *({**BASE, "code": "p4", "chips": n} for n in (13, 64, 256, 1024)),
        *({**BASE, "code": "lfm", "chips": n} for n in (13, 256)),
    ],
    # Points that failed in sweep-3 (targets-only carrier limit, 16 GiB budget).
    "retry": [
        *(
            {"pulses": p, "chip_s": c, "targets": 100, "patches": 0}
            for c, p in itertools.product((10e-9, 25e-9, 50e-9, 100e-9, 200e-9), (64, 256))
        ),
        *(
            {"pulses": 256, "chip_s": c, "targets": 100, "patches": 1_000_000}
            for c in (10e-9, 25e-9, 50e-9, 100e-9, 200e-9)
        ),
        {**BASE, "patches": 3_000_000},
        {**BASE, "targets": 1000, "patches": 0},
        {**BASE, "targets": 3000, "patches": 0},
    ],
    # Targets alone (no clutter): pulses x targets, for the per-target cost profile.
    "targets": [
        {"pulses": p, "chip_s": 25e-9, "targets": t, "patches": 0}
        for p, t in itertools.product((16, 64, 256), (10, 100, 1000))
    ],
    # Execution overlap variants at BASE.
    "overlap": [
        {**BASE, "blocks_in_flight": b, "cuda_graphs": g}
        for b, g in ((1, False), (2, False), (1, True), (2, True))
    ],
}


# One CPI per process: P_cpi x block size x clutter, 10 targets, Barker-13 at 25 ns.
CPI_BASE = {"chip_s": 25e-9, "targets": 10}
CPI_PLANS = {
    "cpi-probe": [{**CPI_BASE, "cpi": 1024, "block": 64, "patches": 0}],
    "cpi": [
        {**CPI_BASE, "cpi": c, "block": b, "patches": n}
        for n, b, c in itertools.product((0, 100_000), (64, 512), (1024, 4096, 16384, 65536))
    ],
}
MAP_ENDPOINT = "cfar.frame_out"

# Closed loop: P_cpi x targets x clutter in blocks of 64, Barker-13 at 25 ns.
CLOSED_POINTS = [
    {"chip_s": 25e-9, "cpi": c, "block": 64, "targets": t, "patches": n}
    for n, t, c in itertools.product((0, 100_000), (10, 100), (256, 1024, 4096))
]
CLOSED_PLANS = {
    "closed-loop": CLOSED_POINTS,
    "closed-loop-probe": [{**CPI_BASE, "cpi": 1024, "block": 64, "patches": 0}],
}
# The same points one CPI per process, for the closed loop's open-loop comparison.
CPI_PLANS["cpi-open"] = CLOSED_POINTS
VERIFY_PLANS = {
    "verify": [
        {**CPI_BASE, "cpi": 1024, "block": 64, "patches": 100_000},
        {**CPI_BASE, "cpi": 1024, "block": 64, "targets": 100, "patches": 0},
    ],
}
VERIFY_DWELLS = 5
VERIFY_GAP_NS = 1_250_000  # verify re-arms at explicit starts after a gap
DWELL_DEFAULTS = {"dwells": 12, "warm": 2}  # one-block dwells (PLANS)
CLOSED_DEFAULTS = {"dwells": 50, "warm": 5}  # closed-loop dwells after warm-up dwells


def name_of(point):
    parts = [
        f"p{point['pulses']}",
        f"c{round(point['chip_s'] * 1e9)}ns",
        f"t{point['targets']}",
        f"k{point['patches']}",
    ]
    if point.get("code", "barker13") != "barker13":
        parts.append(f"{point['code']}x{point['chips']}")
    if point.get("blocks_in_flight", 1) != 1:
        parts.append(f"bif{point['blocks_in_flight']}")
    if point.get("cuda_graphs"):
        parts.append("graphs")
    return "-".join(parts)


def cpi_name(point):
    """The directory name of a CPI sweep point."""
    return (f"cpi{point['cpi']}-b{point['block']}-c{round(point['chip_s'] * 1e9)}ns"
            f"-t{point['targets']}-k{point['patches']}")


def plugin_arguments(args):
    """--plugin arguments for every plug-in installed in the SDK."""
    plugins = sorted((Path(args.sdk) / "lib/curf/plugins").resolve().glob("*.so"))
    return [a for p in plugins for a in ("--plugin", str(p))]


def expand(args, scenario_path, expanded_path, plugin_args):
    """Expand a scenario with curf-run; return the expanded document or the error text."""
    r = subprocess.run(
        [str(Path(args.sdk) / "bin/curf-run"), str(scenario_path), "--expand",
         str(expanded_path), *plugin_args],
        capture_output=True, text=True,
    )
    if r.returncode:
        return None, "expand: " + r.stderr[-1500:]
    return yaml.safe_load(expanded_path.read_text()), None


def bench(args, pipeline_path, result_path, log_path, plugin_args, extra=(), warm=0):
    """One bench process; return its result or the error text."""
    command = [
        str(Path(args.bench).resolve()), str(pipeline_path), str(result_path),
        "--warm", str(warm), *extra, *plugin_args,
    ]
    r = subprocess.run(command, capture_output=True, text=True)
    log_path.write_text(r.stdout + r.stderr)
    if r.returncode:
        return None, "bench: " + (r.stdout + r.stderr)[-1500:]
    return json.loads(result_path.read_text()), None


def first_block_excess(ready_s, map_last):
    """Block 0's interval less the median interval of the later blocks.

    `ready_s` are the per-block completion times from the first push. With `map_last`, the
    last block (which also forms the map) is left out of the median. None without blocks to
    compare.
    """
    intervals = [ready_s[0], *(b - a for a, b in itertools.pairwise(ready_s))]
    others = intervals[1:-1] if map_last else intervals[1:]
    return intervals[0] - statistics.median(others) if others else None


def expand_cpi(point, args, d):
    """Write and expand a CPI point's scenario in `d`; return (expanded, plugin args, error)."""
    d.mkdir(parents=True, exist_ok=True)
    doc = sc.cpi_scenario(point["cpi"], point["block"], point["chip_s"], point["targets"],
                          point["patches"], d)
    scenario_path = d / "scenario.yaml"
    scenario_path.write_text(yaml.safe_dump(doc, sort_keys=False))
    plugin_args = plugin_arguments(args)
    expanded, error = expand(args, scenario_path, d / "expanded.yaml", plugin_args)
    return expanded, plugin_args, error


def consumer_buffers(point):
    """--iq-bytes and --map-bytes: the consumer's buffers, allocated before the first push."""
    samples = sc.samples_per_pulse(point["chip_s"])
    # At most one c64 and three f32 maps of P_cpi x samples (the range bins are fewer than
    # the samples), and one channel of `block` pulses of c64 IQ.
    map_bytes = point["cpi"] * samples * (8 + 3 * 4) + 4 * 256
    return ("--iq-bytes", str(point["block"] * samples * 8), "--map-bytes", str(map_bytes))


def run_cpi_point(point, args, out):
    """Time one CPI point: `args.repeats` x (processing run, simulation-only run)."""
    name = cpi_name(point)
    d = out / name
    expanded, plugin_args, error = expand_cpi(point, args, d)
    if error:
        return {"point": point, "name": name, "error": error}
    min_carriers = 8 * point["targets"] * point["block"]
    pipelines = {}
    for mode, build in (("cpi", sc.processing_only), ("sim", sc.simulation_only)):
        pipeline, _ = build(copy.deepcopy(expanded), min_carriers=min_carriers)
        pipelines[mode] = d / f"pipeline-{mode}.yaml"
        pipelines[mode].write_text(yaml.safe_dump(pipeline, sort_keys=False))

    buffers = consumer_buffers(point)
    iq = buffers[:2]
    repeats = []
    for r in range(args.repeats):
        cpi, error = bench(args, pipelines["cpi"], d / f"cpi-{r}.json", d / f"cpi-{r}.log",
                           plugin_args, (*buffers, "--map", MAP_ENDPOINT))
        if error:
            return {"point": point, "name": name, "error": f"repeat {r} CPI {error}"}
        sim, error = bench(args, pipelines["sim"], d / f"sim-{r}.json", d / f"sim-{r}.log",
                           plugin_args, iq)
        if error:
            return {"point": point, "name": name, "error": f"repeat {r} simulation {error}"}
        stats = cpi["cpi"]
        check = cpi["blocks"] - 1 == stats["map_block"] and stats["map_shape"][1] == point["cpi"]
        if not check:
            return {"point": point, "name": name,
                    "error": f"repeat {r}: map at block {stats['map_block']} of {cpi['blocks']},"
                             f" shape {stats['map_shape']}"}
        # The Session hands out a block once all of its stages are complete, so the last
        # block's IQ cannot be observed before its map. Its processing time (the map delay
        # after its IQ) is that block's time in this run less its time in the
        # simulation-only run, each measured from the end of the block before it.
        last_full = stats["gpu_s"] - (cpi["iq_ready_s"][-2] if cpi["blocks"] > 1 else 0.0)
        last_sim = sim["iq_ready_s"][-1] - (sim["iq_ready_s"][-2] if sim["blocks"] > 1 else 0.0)
        cpi_excess = first_block_excess(cpi["iq_ready_s"], map_last=True)
        sim_excess = first_block_excess(sim["iq_ready_s"], map_last=False)
        repeats.append({
            "cpi_gpu_s": stats["gpu_s"],
            "cpi_wall_s": stats["wall_s"],
            "map_copied_gpu_s": stats["gpu_copied_s"],
            "map_delay_s": last_full - last_sim,
            "last_block_s": last_full,
            "last_block_sim_s": last_sim,
            # The same CPI without processing: synthesis up to the last block's IQ.
            "synthesis_s": sim["iq_ready_s"][-1],
            # Block 0's interval less the median of the others': the cold start. The CPI
            # run's middle blocks exclude the map block; a two-block CPI has none, and then
            # the simulation-only run's figure stands in.
            "first_block_excess_s": cpi_excess if cpi_excess is not None else sim_excess,
            "sim_first_block_excess_s": sim_excess,
            "prepare_s": cpi["prepare_s"],
            "sim_prepare_s": sim["prepare_s"],
            "device_used_after_run": cpi["device_used_after_run"],
            "plan_device_required": cpi["plan_device_required"],
            "plan_device_reserved": cpi["plan_device_reserved"],
        })

    median = {k: statistics.median(row[k] for row in repeats) for k in repeats[0]}
    radar_s = point["cpi"] / sc.PRF_HZ
    processing_s = median["cpi_gpu_s"] - median["synthesis_s"]
    delays = [row["map_delay_s"] for row in repeats]
    return {
        "point": point, "name": name, "mode": "cpi", "repeats": repeats,
        "blocks": cpi["blocks"], "map_shape": stats["map_shape"], "map_bytes": stats["map_bytes"],
        "samples": sc.samples_per_pulse(point["chip_s"]),
        "radar_time_s": radar_s,
        "median": median,
        "processing_s": processing_s,
        "synthesis_share": median["synthesis_s"] / median["cpi_gpu_s"],
        "processing_share": processing_s / median["cpi_gpu_s"],
        "real_time_factor": radar_s / median["cpi_gpu_s"],
        # The same with block 0's cold start taken out: what a running pipeline sustains.
        "steady_real_time_factor": radar_s
        / (median["cpi_gpu_s"] - median["first_block_excess_s"]),
        "first_block_excess_from": "cpi" if cpi["blocks"] > 2 else "simulation",
        "map_delay_min_s": min(delays),
        "map_delay_max_s": max(delays),
        "plan_device_budget": cpi["plan_device_budget"],
    }


def percentile(values, q):
    """Linear interpolation between order statistics (NumPy's default)."""
    v = sorted(values)
    x = q / 100 * (len(v) - 1)
    i = int(x)
    return v[i] + (x - i) * (v[i + 1] - v[i]) if i + 1 < len(v) else v[-1]


def closed_loop_stats(result):
    """One closed-loop process's statistics over its timed dwells (after the warm-up)."""
    warm = result["warm"]

    def timed(key):
        return result[key][warm:]

    rearm = timed("rearm_host_s")
    chips = timed("chips_replaced")
    dwell = timed("dwell_gpu_s")
    excess = [e for e in timed("first_block_excess_s") if e is not None]
    return {
        "rearm_median_s": statistics.median(rearm),
        "rearm_p90_s": percentile(rearm, 90),
        "rearm_max_s": max(rearm),
        # Re-arms that replace the code against those that keep it.
        "rearm_chips_median_s": statistics.median(r for r, c in zip(rearm, chips) if c),
        "rearm_same_code_median_s": statistics.median(r for r, c in zip(rearm, chips) if not c),
        "rearm_gpu_median_s": statistics.median(timed("rearm_gpu_s")),
        "dwell_median_s": statistics.median(dwell),
        "dwell_p90_s": percentile(dwell, 90),
        "dwell_max_s": max(dwell),
        "dwell_wall_median_s": statistics.median(timed("dwell_wall_s")),
        "push_to_map_median_s": statistics.median(timed("push_to_map_gpu_s")),
        "map_copied_median_s": statistics.median(timed("map_copied_gpu_s")),
        "targets_host_median_s": statistics.median(timed("targets_host_s")),
        "dwell_rate_hz": result["dwell_rate_hz"],
        # Dwell 0 is the prepared collection: the process's first CPI, no re-arm.
        "first_dwell_s": result["dwell_gpu_s"][0],
        "first_dwell_excess_s": result["first_block_excess_s"][0],
        "excess_median_s": statistics.median(excess) if excess else None,
        "prepare_s": result["prepare_s"],
        "device_used_after_run": result["device_used_after_run"],
        "plan_device_required": result["plan_device_required"],
    }


def load_open_loop(run):
    """A cpi-open run's rows keyed by their point, for the closed loop's comparison."""
    rows = {}
    for line in (HERE / "data/output" / run / "results.jsonl").read_text().splitlines():
        row = json.loads(line)
        if "error" not in row and row.get("mode") == "cpi":
            rows[cpi_name(row["point"])] = row
    return rows


def run_closed_point(point, args, out, open_loop):
    """Time one closed-loop point: `args.repeats` bench processes, medians over them."""
    name = "loop-" + cpi_name(point)
    d = out / name
    expanded, plugin_args, error = expand_cpi(point, args, d)
    if error:
        return {"point": point, "name": name, "error": error}
    pipeline, _ = sc.processing_only(expanded, min_carriers=8 * point["targets"] * point["block"])
    pipeline_path = d / "pipeline-cpi.yaml"
    pipeline_path.write_text(yaml.safe_dump(pipeline, sort_keys=False))
    (d / "targets.txt").write_text(sc.targets_text(pipeline))
    period_ns = sc.collection_duration_ns(pipeline)  # back to back
    loop = ("--closed-loop", str(args.dwells), "--period-ns", str(period_ns),
            "--targets", str(d / "targets.txt"), "--map", MAP_ENDPOINT, *consumer_buffers(point))
    repeats = []
    for r in range(args.repeats):
        result, error = bench(args, pipeline_path, d / f"loop-{r}.json", d / f"loop-{r}.log",
                              plugin_args, loop, warm=args.warm)
        if error:
            return {"point": point, "name": name, "error": f"repeat {r} {error}"}
        if result["map_shape"][1] != point["cpi"]:
            return {"point": point, "name": name,
                    "error": f"repeat {r}: map shape {result['map_shape']}"}
        repeats.append(closed_loop_stats(result))

    median = {k: statistics.median(rep[k] for rep in repeats) for k in repeats[0]
              if all(rep[k] is not None for rep in repeats)}
    radar_s = point["cpi"] / sc.PRF_HZ
    row = {
        "point": point, "name": name, "mode": "closed-loop", "repeats": repeats,
        "blocks": result["blocks"], "dwells": args.dwells, "warm": args.warm,
        "period_ns": period_ns, "map_shape": result["map_shape"],
        "map_bytes": result["map_bytes"], "samples": sc.samples_per_pulse(point["chip_s"]),
        "radar_time_s": radar_s, "median": median,
        "rearm_max_all_s": max(rep["rearm_max_s"] for rep in repeats),
        # CPI duration / dwell time, the dwell running from the re-arm call to the map.
        "real_time_factor": radar_s / median["dwell_median_s"],
        "rate_real_time_factor": radar_s * median["dwell_rate_hz"],
    }
    match = open_loop.get(cpi_name(point)) if open_loop else None
    if match:
        m = match["median"]
        row["open_loop"] = {
            "run": args.open_loop, "cpi_gpu_s": m["cpi_gpu_s"],
            "first_block_excess_s": m["first_block_excess_s"],
            "prepare_s": m["prepare_s"],
            "real_time_factor": match["real_time_factor"],
            "steady_real_time_factor": match["steady_real_time_factor"],
        }
    return row


def same_bytes(a, b):
    """Whether two files hold the same bytes."""
    return a.stat().st_size == b.stat().st_size and a.read_bytes() == b.read_bytes()


def run_verify_point(point, args, out):
    """The benchmark's configuration: closed-loop maps against fresh sessions."""
    name = "verify-" + cpi_name(point)
    d = out / name
    expanded, plugin_args, error = expand_cpi(point, args, d)
    if error:
        return {"point": point, "name": name, "error": error}
    pipeline, _ = sc.processing_only(expanded, min_carriers=8 * point["targets"] * point["block"])
    pipeline_path = d / "pipeline-cpi.yaml"
    pipeline_path.write_text(yaml.safe_dump(pipeline, sort_keys=False))
    (d / "targets.txt").write_text(sc.targets_text(pipeline))
    buffers = (*consumer_buffers(point), "--map", MAP_ENDPOINT)
    loop_dir = d / "loop"
    loop_dir.mkdir(exist_ok=True)
    # Explicit starts after a gap; dwells 1 and 3 replace the code (P4, then Barker-13).
    period_ns = sc.collection_duration_ns(pipeline) + VERIFY_GAP_NS
    loop = ("--closed-loop", str(VERIFY_DWELLS - 1), "--period-ns", str(period_ns),
            "--targets", str(d / "targets.txt"), "--dump", str(loop_dir), *buffers)
    _, error = bench(args, pipeline_path, d / "loop.json", d / "loop.log", plugin_args, loop,
                     warm=1)
    if error:
        return {"point": point, "name": name, "error": f"closed loop {error}"}
    settings = json.loads((loop_dir / "dwells.json").read_text())
    dwells = []
    for dwell in settings:
        k = dwell["dwell"]
        fresh_dir = d / f"fresh-{k}"
        fresh_dir.mkdir(exist_ok=True)
        fresh_path = d / f"pipeline-fresh-{k}.yaml"
        fresh_path.write_text(yaml.safe_dump(sc.fresh_dwell(pipeline, dwell), sort_keys=False))
        _, error = bench(args, fresh_path, fresh_dir / "result.json", fresh_dir / "bench.log",
                         plugin_args, (*buffers, "--dump", str(fresh_dir)))
        if error:
            return {"point": point, "name": name, "error": f"fresh dwell {k} {error}"}
        fresh = json.loads((fresh_dir / "dwells.json").read_text())[0]
        here, there = loop_dir / f"dwell-{k}.map", fresh_dir / "dwell-0.map"
        dwells.append({
            "dwell": k, "epoch_gps_ns": dwell["epoch_gps_ns"],
            "code": "configured" if dwell["code"] is None else
                    ("barker13" if all(im == 0 for _, im in dwell["code"]) else "p4"),
            "map_bytes": here.stat().st_size,
            "identical": same_bytes(here, there),
            "same_header": all(dwell[key] == fresh[key] for key in
                               ("epoch_gps_ns", "map_epoch_gps_ns", "map_block_index", "tnow")),
            "differs_from_previous": k == 0 or not same_bytes(
                here, loop_dir / f"dwell-{k - 1}.map"),
        })
    # Negative control: dwell 1 (P4) fresh with the configured Barker-13 code must differ,
    # so the replaced code took effect in the closed loop.
    control_dir = d / "control-1"
    control_dir.mkdir(exist_ok=True)
    control_path = d / "pipeline-control-1.yaml"
    control_path.write_text(yaml.safe_dump(sc.fresh_dwell(pipeline, {**settings[1], "code": None}),
                                           sort_keys=False))
    _, error = bench(args, control_path, control_dir / "result.json", control_dir / "bench.log",
                     plugin_args, (*buffers, "--dump", str(control_dir)))
    if error:
        return {"point": point, "name": name, "error": f"negative control {error}"}
    control_differs = not same_bytes(loop_dir / "dwell-1.map", control_dir / "dwell-0.map")
    passed = (control_differs and len(dwells) == VERIFY_DWELLS
              and all(x["identical"] and x["same_header"] and x["differs_from_previous"]
                      for x in dwells))
    # The map dumps (32 MB each at 1,024 pulses) are kept only to inspect a failure.
    if passed:
        for f in (*loop_dir.glob("*.map"), *d.glob("fresh-*/*.map"), *control_dir.glob("*.map")):
            f.unlink()
    return {"point": point, "name": name, "mode": "verify", "period_ns": period_ns,
            "dwells": dwells, "control_differs": control_differs, "pass": passed}


def run_point(point, args, out):
    name = name_of(point)
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    doc = sc.scenario(
        point["pulses"],
        point["chip_s"],
        point["targets"],
        point["patches"],
        args.dwells,
        d,
        code=point.get("code", "barker13"),
        chips=point.get("chips", 13),
    )
    scenario_path = d / "scenario.yaml"
    scenario_path.write_text(yaml.safe_dump(doc, sort_keys=False))
    plugins = sorted((Path(args.sdk) / "lib/curf/plugins").resolve().glob("*.so"))
    plugin_args = [a for p in plugins for a in ("--plugin", str(p))]
    expanded_path = d / "expanded.yaml"
    r = subprocess.run(
        [str(Path(args.sdk) / "bin/curf-run"), str(scenario_path), "--expand",
         str(expanded_path), *plugin_args],
        capture_output=True, text=True,
    )
    if r.returncode:
        return {"point": point, "name": name, "error": "expand: " + r.stderr[-1500:]}
    expanded, _ = sc.simulation_only(
        yaml.safe_load(expanded_path.read_text()),
        blocks_in_flight=point.get("blocks_in_flight", 1),
        cuda_graphs=point.get("cuda_graphs", False),
        min_carriers=8 * point["targets"] * point["pulses"],
    )
    pipeline_path = d / "pipeline.yaml"
    pipeline_path.write_text(yaml.safe_dump(expanded, sort_keys=False))
    result_path = d / "result.json"
    command = [
        str(Path(args.bench).resolve()), str(pipeline_path), str(result_path),
        "--warm", str(args.warm), *plugin_args,
    ]
    start = time.time()
    r = subprocess.run(command, capture_output=True, text=True)
    (d / "bench.log").write_text(r.stdout + r.stderr)
    if r.returncode:
        return {"point": point, "name": name, "error": "bench: " + (r.stdout + r.stderr)[-1500:]}
    result = json.loads(result_path.read_text())
    result.update(point=point, name=name, process_s=time.time() - start,
                  samples=sc.samples_per_pulse(point["chip_s"]),
                  radar_time_per_dwell_s=point["pulses"] / sc.PRF_HZ)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sdk", required=True)
    parser.add_argument("--bench", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument(
        "--plan", required=True, choices=sorted(PLANS | CPI_PLANS | CLOSED_PLANS | VERIFY_PLANS))
    parser.add_argument("--dwells", type=int, default=None,
                        help="dwells per point (default 12; closed loop: 50 timed dwells)")
    parser.add_argument("--warm", type=int, default=None,
                        help="warm-up dwells (default 2; closed loop: 5)")
    parser.add_argument("--repeats", type=int, default=3,
                        help="CPI and closed-loop plans: processes per point")
    parser.add_argument("--open-loop", default=None,
                        help="closed-loop plans: a cpi-open run to compare each point with")
    parser.add_argument("--keep", action="store_true", help="keep per-point configs")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    closed_plan = args.plan in CLOSED_PLANS
    for key, value in (CLOSED_DEFAULTS if closed_plan else DWELL_DEFAULTS).items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if closed_plan and (args.dwells < 2 or args.warm < 1):
        parser.error("the closed loop needs at least 2 dwells and 1 warm-up dwell")
    open_loop = load_open_loop(args.open_loop) if closed_plan and args.open_loop else None
    out = HERE / "data/output" / args.run
    out.mkdir(parents=True, exist_ok=True)
    with (out / "results.jsonl").open("a") as results:
        cpi_plan = args.plan in CPI_PLANS
        if closed_plan:
            points, runner = CLOSED_PLANS[args.plan], (
                lambda point, args, out: run_closed_point(point, args, out, open_loop))
        elif args.plan in VERIFY_PLANS:
            points, runner = VERIFY_PLANS[args.plan], run_verify_point
        elif cpi_plan:
            points, runner = CPI_PLANS[args.plan], run_cpi_point
        else:
            points, runner = PLANS[args.plan], run_point
        for point in points:
            result = runner(point, args, out)
            result["plan"] = args.plan
            results.write(json.dumps(result) + "\n")
            results.flush()
            if "error" in result:
                print(f"{result['name']}: ERROR {result['error'][-400:]}", flush=True)
            elif closed_plan:
                m = result["median"]
                compare = ""
                if "open_loop" in result:
                    compare = (f"; open loop {result['open_loop']['cpi_gpu_s'] * 1e3:.2f} ms"
                               f" per CPI")
                print(
                    f"{result['name']}: re-arm {m['rearm_median_s'] * 1e3:.3f} ms median"
                    f" ({m['rearm_p90_s'] * 1e3:.3f} p90, {result['rearm_max_all_s'] * 1e3:.3f}"
                    f" max), dwell {m['dwell_median_s'] * 1e3:.2f} ms"
                    f" ({m['dwell_p90_s'] * 1e3:.2f} p90), {m['dwell_rate_hz']:.1f} dwells/s,"
                    f" real time {result['real_time_factor']:.2f}x{compare}",
                    flush=True,
                )
            elif result.get("mode") == "verify":
                for x in result["dwells"]:
                    print(f"{result['name']} dwell {x['dwell']} ({x['code']} code): map"
                          f" {'identical' if x['identical'] else 'DIFFERS'},"
                          f" header {'same' if x['same_header'] else 'DIFFERS'}", flush=True)
                print(f"{result['name']}: negative control (dwell 1 fresh with the configured"
                      f" code) {'differs' if result['control_differs'] else 'EQUALS'}",
                      flush=True)
                print(f"{result['name']}: {'PASS' if result['pass'] else 'FAIL'}", flush=True)
            elif cpi_plan:
                m = result["median"]
                print(
                    f"{result['name']}: CPI {m['cpi_gpu_s'] * 1e3:.1f} ms GPU"
                    f" ({m['cpi_wall_s'] * 1e3:.1f} ms wall), map delay"
                    f" {m['map_delay_s'] * 1e3:.2f} ms, first-block excess"
                    f" {m['first_block_excess_s'] * 1e3:.2f} ms, synthesis"
                    f" {result['synthesis_share'] * 100:.0f}%, real time"
                    f" {result['real_time_factor']:.2f}x"
                    f" (steady {result['steady_real_time_factor']:.2f}x)",
                    flush=True,
                )
            else:
                print(
                    f"{result['name']}: steady {result['steady_median_s'] * 1e3:.2f} ms/dwell"
                    f" (max {result['steady_max_s'] * 1e3:.2f}), first"
                    f" {result['first_dwell_s'] * 1e3:.1f} ms, prepare {result['prepare_s']:.2f} s,"
                    f" IQ {result['iq_bytes_per_dwell'] / 2**20:.1f} MiB",
                    flush=True,
                )
            if not args.keep:
                for f in ("expanded.yaml",):
                    (out / result["name"] / f).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
