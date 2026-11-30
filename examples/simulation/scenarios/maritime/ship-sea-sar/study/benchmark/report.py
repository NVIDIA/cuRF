# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Statistics, item shares, the diagnostics-off check, the comparison evaluation and the
benchmark tables, from the run.json records of a benchmark directory."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import cases
import kernels
import numpy as np
import syncs

GIB = 1024.0 ** 3
ROWS_PER_BLOCK = 16
GAIN = 0.10            # smallest accepted gain
REGRESSION = 0.03      # regression rule
MEMORY_RELATIVE = 0.05
MEMORY_ABSOLUTE_GIB = 0.25
TIER_B_EPSILON = 1e-8
TIER_C_EPSILON = 1e-2
SHARE_THRESHOLD = 0.10  # smallest item share worth an attempt
TIE_ORDER = ("K1", "K2", "K3", "K5", "K4")
ITEMS = {
    "K0": "Diagnostics not free when off",
    "K1": "Graph capture of evaluate / host syncs per block",
    "K2": "Per-anchor host copies and seed uploads",
    "K3": "Per-row IAS and sea-surface refits",
    "K4": "Refinement of partly blocked cells",
    "K5": "Candidate union size and window uploads",
    "K6": "Discovery kernels",
    "K7": "Seakeeping prepare",
    "K8": "Clutter hull path",
    "K9": "Sea patch sampling and vertex motion",
    "K10": "PO tiles and per-pulse path carriers",
    "K11": "Other complex_scene kernels",
}
# Kernels that only the diagnostics launch (the hulls' masked/shadowed split).
DIAGNOSTIC_KERNELS = {"reset_crossings_kernel", "advance_crossings_kernel", "tally_classes_kernel"}
SEA_SPACING_M = 0.5    # the sea patch lattice
OUTSIDE_GROUPS = ("synthesis", "receive", "ocean_sampling", "clutter", "schedule", "waveform", "sar_image", "other",
                  "unmapped")


# --- single-run statistics -----------------------------------------------------------------------


def percentile(values, q):
    return float(np.percentile(np.asarray(values, dtype=float), q)) if len(values) else None


def timing(record: dict) -> dict:
    """M1 and M2 of one run from its block stamps (block 0 excluded from M1)."""
    blocks = record["blocks"]
    stamps = record.get("block_s", {})
    stopped = record.get("stopped_after_blocks")
    if stopped and record.get("tool", "plain") == "plain":
        # A short comparison run, stopped on purpose once `stopped` blocks were out.
        blocks = stopped
        stamps = {k: v for k, v in stamps.items() if int(k) < stopped}
        out = {"complete": len(stamps) == stopped, "stopped_after_blocks": stopped}
    else:
        out = {"complete": len(stamps) == blocks and record["exit_code"] == 0}
    if len(stamps) < 2:
        return out
    times = [stamps[str(k)] for k in range(blocks) if str(k) in stamps]
    intervals = np.diff(times)
    median = float(np.median(intervals))
    out.update({
        "intervals_s": intervals.tolist(),
        "m1_median_s": median, "m1_p10_s": percentile(intervals, 10), "m1_p90_s": percentile(intervals, 90),
        "setup_s": times[0] - median, "total_s": record["wall_s"],
    })
    if len(intervals) >= 20:
        first, last = float(np.median(intervals[:10])), float(np.median(intervals[-10:]))
        out["trend"] = bool(out["m1_p90_s"] / out["m1_p10_s"] > 2.0 or abs(last - first) > 0.2 * first)
    files = record.get("file_s", {})
    if len(files) == blocks:
        file_median = float(np.median(np.diff([files[str(k)] for k in range(blocks)])))
        out["file_m1_median_s"] = file_median
        out["file_disagreement"] = abs(file_median - median) > 0.002
    return out


def noisy(records: list[dict], limit: float) -> bool:
    medians = [r["m1_median_s"] for r in records if r.get("m1_median_s")]
    return len(medians) >= 2 and (max(medians) - min(medians)) > limit * float(np.median(medians))


def array_sha256(array: np.ndarray) -> str:
    digest = hashlib.sha256(f"{array.dtype.str}{array.shape}".encode())
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def stat(values: list[float]) -> dict | None:
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {"median": float(np.median(values)), "min": float(min(values)), "max": float(max(values)), "n": len(values)}


# --- diagnostics (M9) ---------------------------------------------------------------------------

SEAKEEPING_LINE = re.compile(r"seakeeping diagnostics: entity (\d+), method (\w+), (\d+) waves, (\d+) rows at "
                             r"([\d.]+) s from ([-\d.]+) s")


def parse_diagnostics(stderr: str) -> dict:
    out = {"scene_sbr": None, "seakeeping": [], "clutter_blocks": 0, "memory_plan": None}
    hulls = {"hull_masked": 0, "hull_shadowed": 0, "hull_undetermined": 0}
    for line in stderr.splitlines():
        if "scene_sbr diagnostics {" in line:
            out["scene_sbr"] = json.loads(line[line.index("{"):])
        elif "seakeeping diagnostics:" in line:
            m = SEAKEEPING_LINE.search(line)
            if m:
                out["seakeeping"].append({"entity": int(m[1]), "method": m[2], "waves": int(m[3]), "rows": int(m[4]),
                                          "step_s": float(m[5])})
        elif "sea_clutter ocean diagnostics {" in line:
            record = json.loads(line[line.index("{"):])
            out["clutter_blocks"] += 1
            for key in hulls:
                hulls[key] += int(record.get(key, 0))
        elif line.startswith('{"memory_plan"'):
            out["memory_plan"] = json.loads(line)["memory_plan"]
    if out["clutter_blocks"]:
        out["hulls_per_block"] = {k: v / out["clutter_blocks"] for k, v in hulls.items()}
    sbr = out["scene_sbr"]
    if sbr:
        seconds = sbr.get("anchor_seconds", [])
        out["work"] = {
            "anchor_count": sbr["anchor_count"], "anchor_seconds_sum": float(sum(seconds)),
            "anchor_seconds_median": percentile(seconds, 50),
            "anchors_per_second": sbr["anchor_count"] / sum(seconds) if seconds and sum(seconds) else None,
            "candidates": sbr["candidates"], "candidates_with_surface": sbr["candidates_with_surface"],
            "candidates_across_meshes": sbr["candidates_across_meshes"], "slots_used": sbr["slots_used"],
            "slots": sbr["slots"], "surface_update_s": sbr.get("surface_update_s"),
            "largest_patch_triangles": max((2 * (p["x_m"][1] - p["x_m"][0]) * (p["y_m"][1] - p["y_m"][0])
                                            / SEA_SPACING_M ** 2
                                            for p in sbr.get("surface_patches", [])), default=0),
        }
    return out


# --- per config --------------------------------------------------------------------------------


def runs_of(root: Path, state: str, key: str) -> dict[str, dict]:
    out = {}
    for path in sorted((root / "runs" / state / key).glob("*/run.json")):
        out[path.parent.name] = json.loads(path.read_text())
    return out


def refresh_ncu(root: Path, state: str, key: str, runs: dict[str, dict]) -> None:
    """Regroups every ncu run of a config from its launches.npz (the current group map)."""
    for label, record in runs.items():
        path = root / "runs" / state / key / label / "launches.npz"
        if "ncu" in record and path.exists():
            record["ncu"] = kernels.full_summary(kernels.load(path), record["blocks"], record.get("stopped_after_blocks"))


def summarize_config(root: Path, state: str, key: str) -> dict:
    runs = runs_of(root, state, key)
    refresh_ncu(root, state, key, runs)
    timed = [r for label, r in runs.items() if label.startswith("timed-")]
    usable = [r for r in timed if r.get("complete") and not r["shared_gpu"]]
    out = {"config": key, "repeats": len(usable), "shared_gpu_runs": sum(r["shared_gpu"] for r in timed)}
    if usable:
        intervals = np.concatenate([r["intervals_s"] for r in usable])
        out["m1"] = stat([r["m1_median_s"] for r in usable])
        out["m1_pooled_p10_s"], out["m1_pooled_p90_s"] = percentile(intervals, 10), percentile(intervals, 90)
        out["setup"] = stat([r["setup_s"] for r in usable])
        out["total"] = stat([r["total_s"] for r in usable])
        out["peak_gib"] = max(r["gpu"]["peak_gib"] for r in usable)
        out["f_run_hz"] = float(np.median([r["gpu"]["sm_mhz_median"] for r in usable if r["gpu"]["sm_mhz_median"]])) * 1e6
        out["trend_runs"] = [r["label"] for r in usable if r.get("trend")]
        out["file_disagreement_runs"] = [r["label"] for r in usable if r.get("file_disagreement")]
        out["identity"] = usable[0]["outputs"]["files"]
        out["deterministic"] = all(r["outputs"]["files"] == out["identity"] for r in usable)
        out["quiet_wait_s"] = stat([r["quiet_wait_s"] for r in timed])
    if "ncu" in runs and runs["ncu"].get("exit_code") not in (0, None) and not runs["ncu"].get("stopped_after_blocks"):
        out["ncu_partial"] = True  # a stopped profile: its blocks are incomplete, not M3
    elif "ncu" in runs and "ncu" in runs["ncu"]:
        ncu = runs["ncu"]["ncu"]
        out["ncu"] = {k: v for k, v in ncu.items() if k not in ("names", "per_block_total_s")}
        out["ncu_names"] = ncu["names"]
        if "f_run_hz" in out and ncu["f_ncu_hz"]:
            scale = ncu["f_ncu_hz"] / out["f_run_hz"]
            out["clock_scale"] = scale
            out["m4_host_share"] = 1.0 - ncu["gpu_per_block_s"] * scale / out["m1"]["median"]
    if "ncu-2" in runs and "ncu" in runs["ncu-2"] and "ncu" in out:
        a, b = out["ncu"]["gpu_per_block_s"], runs["ncu-2"]["ncu"]["gpu_per_block_s"]
        out["s_ncu"] = abs(a - b) / min(a, b)
    if "diagnostics" in runs:
        stderr = (root / "runs" / state / key / "diagnostics" / "stderr.log").read_text(errors="replace")
        out["diagnostics"] = parse_diagnostics(stderr)
        out["diagnostics_run"] = {k: runs["diagnostics"].get(k) for k in ("m1_median_s", "m1_p10_s", "m1_p90_s",
                                                                           "setup_s", "total_s", "exit_code")}
        out["diagnostics_identity"] = runs["diagnostics"]["outputs"]["files"]
    if "ncu-diagnostics" in runs and "ncu" in runs["ncu-diagnostics"]:
        out["ncu_diagnostics_names"] = runs["ncu-diagnostics"]["ncu"]["names"]
        out["ncu_diagnostics_blocks"] = runs["ncu-diagnostics"]["ncu"]["block_starts"]
    if "end-to-end" in runs:
        out["end_to_end_s"] = runs["end-to-end"]["wall_s"]
    if "cuda-gdb" in runs:
        out["cuda_gdb"] = runs["cuda-gdb"]
    case_json = root / "configs" / key / "case.json"
    if case_json.exists():
        record = json.loads(case_json.read_text())
        out["case"] = {k: record.get(k) for k in ("paths_per_row", "max_tile_m", "blocks", "tiles")}
        out["case"]["run"] = record["run"]["name"]
        out["case"]["pulses"] = record["geometry"].get("pulses")
    return out


# --- M5 per block -------------------------------------------------------------------------------


def sync_rows(summary: dict) -> list[dict] | None:
    key = summary["config"]
    if key.startswith("B5"):
        return None
    blocks = summary.get("case", {}).get("blocks") or 0
    events = {"block": 1.0, "growth": None, "statistics": 0.0, "sea_sample": None}
    meshes = len(summary.get("case", {}).get("tiles") or {})
    events["mesh"] = float(meshes)
    work = (summary.get("diagnostics") or {}).get("scene_sbr")
    if work:
        sea = "surface_patches" in work
        windows = syncs.window_events(work["anchors"], ROWS_PER_BLOCK, blocks, sea)[1:]
        events["evaluate_call"] = float(np.mean([w["evaluate_call"] for w in windows])) if windows else 0.0
        events["window_change"] = float(np.mean([w["window_change"] for w in windows])) if windows else 0.0
    else:
        events["evaluate_call"] = events["window_change"] = 0.0
        events["mesh"] = 0.0 if not key.startswith("B4") else events["mesh"]
    ncu_events = (summary.get("ncu") or {}).get("events") or {}
    events["compaction"] = ncu_events.get("compactions")
    events["ray_launch"] = ncu_events.get("ray_launches")
    events["hull_ray_launch"] = ncu_events.get("hull_ray_launches")
    events["hull_block"] = 1.0 if key == "B4-moving" else 0.0
    if key.startswith("B4"):  # no scene_sbr: only the hull path applies
        for trigger in ("block", "mesh", "evaluate_call", "window_change", "compaction", "ray_launch"):
            events[trigger] = 0.0
    rows = syncs.per_block_counts(events)
    return rows


# --- shares --------------------------------------------------------------------------------------


def group_share(summary: dict, groups: tuple[str, ...]) -> float | None:
    ncu, m1 = summary.get("ncu"), summary.get("m1")
    if not ncu or not m1 or "clock_scale" not in summary:
        return None
    seconds = sum(ncu["groups_per_block_s"].get(g, 0.0) for g in groups)
    return seconds * summary["clock_scale"] / m1["median"]


def host_idle_s(summary: dict) -> float | None:
    if "m4_host_share" not in summary:
        return None
    return summary["m4_host_share"] * summary["m1"]["median"]


def seakeeping_cost(summary: dict) -> float:
    """rows x waves of the run's seakeeping tables (the prepare's forcing work)."""
    tables = (summary.get("diagnostics") or {}).get("seakeeping") or []
    return float(sum(t["rows"] * t["waves"] for t in tables))


def shares(summaries: dict[str, dict]) -> dict[str, dict[str, float | None]]:
    """s(K, c) for every item and config (mapped cost over the metric of the same scope)."""
    out = {k: {} for k in ITEMS}
    ship = [k for k in ("B1", "B2", "B3") if k in summaries]
    for key in ship:
        s = summaries[key]
        rows = sync_rows(s) or []
        waits = syncs.total_per_block(rows, diagnostics=False) or 1.0
        refinement_waits = sum(r["waits_per_block"] or 0 for r in rows if r["trigger"] == "compaction")
        window_waits = sum(r["waits_per_block"] or 0 for r in rows if r["trigger"] == "window_change")
        idle = host_idle_s(s)
        m1 = s["m1"]["median"] if s.get("m1") else None
        out["K1"][key] = s.get("m4_host_share")
        work = (s.get("diagnostics") or {}).get("work") or {}
        ncu = s.get("ncu") or {}
        if work and ncu and s.get("total") and "clock_scale" in s:
            discovery_gpu = ncu["setup_groups_s"].get("discovery", 0.0) * s["clock_scale"]
            out["K2"][key] = (work["anchor_seconds_sum"] - discovery_gpu) / s["total"]["median"]
            out["K6"][key] = discovery_gpu / s["total"]["median"]
        out["K3"][key] = group_share(s, ("as_build",))
        refine = group_share(s, ("sbr_refine",))
        if refine is not None and idle is not None and m1:
            out["K4"][key] = refine + idle * refinement_waits / waits / m1
        evaluation = group_share(s, ("sbr_eval",))
        if evaluation is not None and idle is not None and m1:
            outside = 0.0 if (work.get("anchor_count", 0) <= 2 or key != "B1") else 1.0
            out["K5"][key] = evaluation * outside + idle * window_waits / waits / m1
        out["K9"][key] = group_share(s, ("surface_patch",))
        out["K10"][key] = group_share(s, ("po_tiles", "path_carriers", "sbr_eval"))
        out["K11"][key] = None
    if "B4-moving" in summaries and "B4-nohull" in summaries:
        moving, nohull = summaries["B4-moving"], summaries["B4-nohull"]
        if moving.get("m1") and nohull.get("m1"):
            m1 = (moving["m1"]["median"] - nohull["m1"]["median"]) / moving["m1"]["median"]
            m2 = (moving["total"]["median"] - nohull["total"]["median"]) / moving["total"]["median"]
            out["K8"]["B4"] = max(m1, m2)
    pairs = (("B5-p-a", "B5-p-a-track"), ("B5-p-ss5-10-cross", "B5-p-ss5-10-cross-track"))
    for pose, track in pairs:
        if pose in summaries and track in summaries and summaries[pose].get("setup") and summaries[track].get("setup"):
            m6 = summaries[pose]["setup"]["median"] - summaries[track]["setup"]["median"]
            summaries[pose]["m6_s"] = m6
            out["K7"][pose] = m6 / summaries[pose]["total"]["median"]
    # K7 on the SAR runs: the pose run's prepare scaled by rows x waves (an estimate).
    reference = summaries.get("B5-p-ss5-10-cross")
    if reference and "m6_s" in reference and seakeeping_cost(reference):
        for key in ("B2", "B3"):
            if key in summaries and summaries[key].get("total") and seakeeping_cost(summaries[key]):
                estimate = reference["m6_s"] * seakeeping_cost(summaries[key]) / seakeeping_cost(reference)
                out["K7"][key] = estimate / summaries[key]["total"]["median"]
    return out


def ranking(item_shares: dict[str, dict[str, float | None]]) -> list[dict]:
    rows = []
    for item, by_case in item_shares.items():
        values = [v for v in by_case.values() if v is not None]
        s_max = max(values) if values else None
        rows.append({"item": item, "name": ITEMS[item], "shares": by_case, "s_max": s_max,
                     "attempt": s_max is not None and s_max >= SHARE_THRESHOLD})
    tie = {item: i for i, item in enumerate(TIE_ORDER)}
    rows.sort(key=lambda r: (-(r["s_max"] or 0.0), tie.get(r["item"], len(tie)), int(r["item"][1:])))
    return rows


def outside_shares(summaries: dict[str, dict]) -> dict[str, dict[str, float | None]]:
    return {g: {k: group_share(s, (g,)) for k, s in summaries.items()} for g in OUTSIDE_GROUPS}


# --- diagnostics-off check ----------------------------------------------------------------------


def diagnostics_check(summaries: dict[str, dict]) -> list[dict]:
    rows = []
    for key in ("B2", "B4-moving", "B5-p-a"):
        s = summaries.get(key)
        if not s or "identity" not in s:
            continue
        row = {"config": key, "identical": s.get("diagnostics_identity") == s["identity"]}
        off, on = s.get("ncu_names"), s.get("ncu_diagnostics_names")
        if off and on:
            on_only = set(on) - set(off)
            known = {name for name, entry in off.items() if entry["short"] in DIAGNOSTIC_KERNELS}
            row["diagnostics_only_kernels_when_off"] = sorted(known)
            blocks_off, blocks_on = s["ncu"]["block_starts"], s.get("ncu_diagnostics_blocks") or 1
            row["launch_count_differences"] = sorted(
                name for name in set(on) & set(off)
                if abs(on[name]["launches"] / blocks_on - off[name]["launches"] / blocks_off) > 1e-9)
            row["kernels_only_with_diagnostics"] = sorted(on_only)
        row["diagnostics_only_waits_when_off"] = "none (code check: every diagnostics-only wait in syncs.INVENTORY " \
                                                 "is behind settings_.diagnostics / count_classes)"
        run = s.get("diagnostics_run") or {}
        if s.get("m1") and run.get("m1_median_s"):
            half_off = (s["m1_pooled_p90_s"] - s["m1_pooled_p10_s"]) / 2
            half_on = (run["m1_p90_s"] - run["m1_p10_s"]) / 2
            row["m1_off_s"], row["m1_on_s"] = s["m1"]["median"], run["m1_median_s"]
            row["not_slower_when_off"] = s["m1"]["median"] <= run["m1_median_s"] + max(half_off, half_on)
            row["cost_of_on_m1"] = run["m1_median_s"] / s["m1"]["median"] - 1.0
            row["cost_of_on_setup_s"] = run["setup_s"] - s["setup"]["median"]
        rows.append(row)
    return rows


# --- comparison evaluation ----------------------------------------------------------------------


def relative_change(before: float, after: float) -> float:
    return (before - after) / before


def evaluate_attempt(root: Path, baseline: Path) -> dict:
    """Tier, gain and regression of the after state against the before state, per config."""
    base = json.loads((baseline / "benchmark.json").read_text()) if (baseline / "benchmark.json").exists() else {}
    s_ncu = (base.get("configs", {}).get("B2") or {}).get("s_ncu", 0.0)
    out = {"s_ncu": s_ncu, "configs": {}, "tier": "A"}
    gain_cases, regressions = [], []
    keys = sorted({p.name for p in (root / "runs" / "before").iterdir()}) if (root / "runs" / "before").exists() else []
    for key in keys:
        before, after = summarize_config(root, "before", key), summarize_config(root, "after", key)
        entry = {"identical": before.get("identity") == after.get("identity")}
        if not entry["identical"]:
            entry.update(difference(root, key))
            out["tier"] = "C" if entry.get("epsilon", 0) > TIER_B_EPSILON else max(out["tier"], "B")
        metrics = {}
        for name, field in (("M1", "m1"), ("M2", "total")):
            b, a = before.get(field), after.get(field)
            if b and a:
                gain = relative_change(b["median"], a["median"])
                metrics[name] = {"before": b, "after": a, "gain": gain,
                                 "outside_noise": a["max"] < b["min"],
                                 "regression": -gain > REGRESSION and a["min"] > b["max"]}
        if before.get("ncu") and after.get("ncu"):
            b, a = before["ncu"]["gpu_per_block_s"], after["ncu"]["gpu_per_block_s"]
            gain = relative_change(b, a)
            metrics["M3"] = {"before": b, "after": a, "gain": gain, "outside_noise": gain > 3 * s_ncu,
                             "regression": -gain > REGRESSION and -gain > 3 * s_ncu}
        if before.get("peak_gib") is not None and after.get("peak_gib") is not None:
            limit = max(MEMORY_RELATIVE * before["peak_gib"], MEMORY_ABSOLUTE_GIB)
            metrics["M7a"] = {"before": before["peak_gib"], "after": after["peak_gib"],
                              "regression": after["peak_gib"] > before["peak_gib"] + limit}
        entry["metrics"] = metrics
        if any(m.get("gain", 0) >= GAIN and m.get("outside_noise") for n, m in metrics.items() if n != "M7a"):
            gain_cases.append(key)
        if any(m.get("regression") for m in metrics.values()):
            regressions.append(key)
        if any(e for e in (before.get("shared_gpu_runs"), after.get("shared_gpu_runs"))):
            entry["shared_gpu_runs"] = [before.get("shared_gpu_runs"), after.get("shared_gpu_runs")]
        out["configs"][key] = entry
    out["gain_cases"], out["regression_cases"] = gain_cases, regressions
    out["accept_c_and_regression"] = bool(gain_cases) and not regressions
    out["note"] = ("The test suites (zero warnings, the full regression where shared code changed) and "
                   "the undeclared-memory rule are checked outside this script; tier B needs a "
                   "floating-point reason, tier C a reason recorded before the change.")
    return out


def difference(root: Path, key: str) -> dict:
    """epsilon_c of the phase histories, or the B5 pose DOFs' relative RMS differences."""
    before, after = root / "arrays" / "before" / key, root / "arrays" / "after" / key
    if before.with_suffix(".npy").exists() and after.with_suffix(".npy").exists():
        a, b = np.load(after.with_suffix(".npy")), np.load(before.with_suffix(".npy"))
        if a.shape != b.shape:
            return {"epsilon": float("inf"), "shape_differs": True}
        diff = a.astype(np.complex128) - b.astype(np.complex128)
        return {"epsilon": float(np.sum(np.abs(diff) ** 2) / np.sum(np.abs(b.astype(np.complex128)) ** 2))}
    if before.with_suffix(".npz").exists() and after.with_suffix(".npz").exists():
        worst = 0.0
        out = {}
        with np.load(before.with_suffix(".npz")) as b, np.load(after.with_suffix(".npz")) as a:
            for field in ("positions", "velocities"):
                for dof in range(3):
                    x, y = b[field][..., dof].astype(float), a[field][..., dof].astype(float)
                    rms = float(np.sqrt(np.mean(x ** 2))) or 1.0
                    value = float(np.sqrt(np.mean((y - x) ** 2))) / rms
                    out[f"{field}_{'xyz'[dof]}"] = value
                    worst = max(worst, value)
        return {"pose_relative_rms": out, "epsilon": worst}
    return {"epsilon": None}


def gain_cell(metrics: dict, name: str) -> str:
    """A gain in %, starred when outside the noise, REG when it is a regression."""
    if name not in metrics:
        return "-"
    flag = " *" if metrics[name].get("outside_noise") else ""
    flag += " REG" if metrics[name].get("regression") else ""
    return f"{100 * metrics[name]['gain']:+.1f} %{flag}"


def attempt_markdown(evaluation: dict) -> str:
    lines = [f"tier {evaluation['tier']}, s_ncu {evaluation['s_ncu']:.4f}, gain on {evaluation['gain_cases']}, "
             f"regressions on {evaluation['regression_cases']}", "",
             "| config | identical | epsilon | M1 gain | M2 gain | M3 gain | M7a before -> after |", "|---|---|---|---|---|---|---|"]
    for key, entry in evaluation["configs"].items():
        metrics = entry["metrics"]
        memory = (f"{metrics['M7a']['before']:.2f} -> {metrics['M7a']['after']:.2f} GiB"
                  if "M7a" in metrics else "-")
        gains = " | ".join(gain_cell(metrics, name) for name in ("M1", "M2", "M3"))
        lines.append(f"| {key} | {entry['identical']} | {entry.get('epsilon', '-')} | {gains} | {memory} |")
    return "\n".join(lines)


# --- cuda-gdb (M5 cross-check) ----------------------------------------------------------------


def gdb_counts(log: Path, symbols: tuple[str, ...]) -> dict:
    marks, end = [], None
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("MARK "):
            parts = line.split()
            marks.append((parts[1], [int(v) for v in parts[2:]]))
        elif line.startswith("END "):
            end = [int(v) for v in line.split()[1:]]
    starts = [counts for name, counts in marks if name == "compute_poses"]
    writes = [counts for name, counts in marks if name == "write"]
    out = {"blocks_marked": len(starts), "total": dict(zip(symbols, end, strict=True)) if end else None}
    if len(starts) >= 3:
        per_block = np.diff(np.array(starts), axis=0)[1:]  # blocks 1 .. B-2 (start to start)
        out["per_block_mean"] = dict(zip(symbols, per_block.mean(axis=0).tolist(), strict=True))
    if len(starts) >= 2 and len(writes) == len(starts):
        inside = np.array(writes) - np.array(starts)  # compute_poses .. write: scene_sbr's own waits
        out["scene_sbr_per_block_mean"] = dict(zip(symbols, inside[1:].mean(axis=0).tolist(), strict=True))
    return out


# --- benchmark.json and tables ------------------------------------------------------------------


def write(root: Path, state: str = "base") -> dict:
    keys = [c.key for c in cases.CONFIGS if (root / "runs" / state / c.key).exists()]
    summaries = {key: summarize_config(root, state, key) for key in keys}
    item_shares = shares(summaries)
    benchmark = {
        "environment": json.loads((root / "environment.json").read_text()) if (root / "environment.json").exists() else None,
        "configs": summaries,
        "syncs": {key: sync_rows(s) for key, s in summaries.items()},
        "items": ranking(item_shares),
        "outside": outside_shares(summaries),
        "diagnostics_check": diagnostics_check(summaries),
    }
    (root / "benchmark.json").write_text(json.dumps(benchmark, indent=1, default=float) + "\n")
    (root / "tables.md").write_text(tables(benchmark))
    return benchmark


def ms(value: float | None) -> str:
    return "-" if value is None else f"{1e3 * value:.1f}"


def pct(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f} %"


def tables(benchmark: dict) -> str:
    configs = benchmark["configs"]
    lines = ["# Ship-sea benchmark tables", ""]
    lines += ["## Cases", "", "| config | run | pulses | blocks | tiles | anchors | anchors/s | candidates | "
              "slots_used / slots | largest patch triangles | max_paths_per_row |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, s in configs.items():
        case = s.get("case", {})
        work = (s.get("diagnostics") or {}).get("work") or {}
        lines.append(f"| {key} | {case.get('run')} | {case.get('pulses')} | {case.get('blocks')} | {case.get('tiles')} | "
                     f"{work.get('anchor_count', '-')} | {work.get('anchors_per_second') or 0:.1f} | "
                     f"{work.get('candidates', '-')} | {work.get('slots_used', '-')} / {work.get('slots', '-')} | "
                     f"{work.get('largest_patch_triangles', '-')} | {case.get('paths_per_row')} |")
    lines += ["", "## Baseline time", "", "| config | M1 median [min-max] (p10-p90) ms | M2 setup s | M2 total s | "
              "M3 GPU/block ms (f_ncu GHz) | M4 host+idle | M7a GiB | M8 s |", "|---|---|---|---|---|---|---|---|"]
    for key, s in configs.items():
        if not s.get("m1"):
            continue
        ncu = s.get("ncu") or {}
        lines.append(
            f"| {key} | {ms(s['m1']['median'])} [{ms(s['m1']['min'])}-{ms(s['m1']['max'])}] "
            f"({ms(s['m1_pooled_p10_s'])}-{ms(s['m1_pooled_p90_s'])}) | {s['setup']['median']:.2f} | "
            f"{s['total']['median']:.1f} | {ms(ncu.get('gpu_per_block_s'))} ({(ncu.get('f_ncu_hz') or 0) / 1e9:.2f}) | "
            f"{pct(s.get('m4_host_share'))} | {s['peak_gib']:.2f} | {s.get('end_to_end_s') or '-'} |")
    lines += ["", "## GPU per block by group (ms, % of M3)", ""]
    groups = sorted({g for s in configs.values() for g in ((s.get("ncu") or {}).get("groups_per_block_s") or {})})
    lines += ["| group | " + " | ".join(configs) + " |", "|---|" + "---|" * len(configs)]
    for group in groups:
        cells = []
        for s in configs.values():
            ncu = s.get("ncu") or {}
            value = (ncu.get("groups_per_block_s") or {}).get(group)
            cells.append("-" if value is None else f"{1e3 * value:.2f} ({100 * value / ncu['gpu_per_block_s']:.0f} %)")
        lines.append(f"| {group} | " + " | ".join(cells) + " |")
    lines.append("| setup phase (s) | " + " | ".join(f"{(s.get('ncu') or {}).get('setup_s', 0):.2f}" for s in configs.values()) + " |")
    lines += ["", "## Top kernels", ""]
    for key, s in configs.items():
        ncu = s.get("ncu")
        if not ncu:
            continue
        lines += [f"### {key}", "", "| kernel | group | launches/block | ms/block | % |", "|---|---|---|---|---|"]
        for row in ncu["kernels"][:10]:
            lines.append(f"| {row['kernel']} | {row['group']} | {row['launches_per_block']:.1f} | "
                         f"{1e3 * row['s_per_block']:.2f} | {100 * row['s_per_block'] / ncu['gpu_per_block_s']:.1f} |")
        lines.append("")
    lines += ["## Host waits per block (M5)", "", "| source | call | trigger | diag only | " +
              " | ".join(k for k in benchmark["syncs"] if benchmark["syncs"][k]) + " |",
              "|---|---|---|---|" + "---|" * sum(1 for v in benchmark["syncs"].values() if v)]
    sync_tables = {k: v for k, v in benchmark["syncs"].items() if v}
    for index, wait in enumerate(syncs.INVENTORY):
        cells = []
        for rows in sync_tables.values():
            value = rows[index]["waits_per_block"]
            cells.append("?" if value is None else f"{value:g}")
        lines.append(f"| {wait.source} | {wait.call} | {wait.trigger} | {'yes' if wait.diagnostics_only else 'no'} | "
                     + " | ".join(cells) + " |")
    lines += ["", "## Seakeeping prepare (M6)", "", "| config | table rows | waves | M6 s | pose-run wall s | share |",
              "|---|---|---|---|---|---|"]
    for key in ("B5-p-a", "B5-p-ss5-10-cross"):
        s = configs.get(key)
        if s and "m6_s" in s:
            tables_ = (s.get("diagnostics") or {}).get("seakeeping") or []
            lines.append(f"| {key} | {[t['rows'] for t in tables_]} | {[t['waves'] for t in tables_]} | "
                         f"{s['m6_s']:.2f} | {s['total']['median']:.2f} | {pct(s['m6_s'] / s['total']['median'])} |")
    lines += ["", "## Diagnostics off", "", "| config | identical | diag-only kernels when off | "
              "launch differences | M1 off / on ms | not slower | cost of on (M1, setup s) |", "|---|---|---|---|---|---|---|"]
    for row in benchmark["diagnostics_check"]:
        lines.append(f"| {row['config']} | {row['identical']} | {row.get('diagnostics_only_kernels_when_off', '-')} | "
                     f"{len(row.get('launch_count_differences', []))} | {ms(row.get('m1_off_s'))} / {ms(row.get('m1_on_s'))} | "
                     f"{row.get('not_slower_when_off', '-')} | {pct(row.get('cost_of_on_m1'))}, "
                     f"{row.get('cost_of_on_setup_s', 0):.2f} |")
    lines += ["", "## Items", "", "| item | name | shares | s_max | attempt |", "|---|---|---|---|---|"]
    for row in benchmark["items"]:
        shares_text = ", ".join(f"{k} {pct(v)}" for k, v in row["shares"].items() if v is not None) or "-"
        lines.append(f"| {row['item']} | {row['name']} | {shares_text} | {pct(row['s_max'])} | "
                     f"{'yes' if row['attempt'] else 'no'} |")
    lines += ["", "## Outside the boundary", "", "| group | shares |", "|---|---|"]
    for group, by_case in benchmark["outside"].items():
        text = ", ".join(f"{k} {pct(v)}" for k, v in by_case.items() if v)
        if text:
            lines.append(f"| {group} | {text} |")
    return "\n".join(lines) + "\n"
