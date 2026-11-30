#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark of the ship-sea layer.

    benchmark.py prepare  NAME --sdk SDK [--cases B2,B4]
    benchmark.py baseline NAME --sdk SDK [--cases ...] [--repeats 3] [--skip ncu,e2e,gdb]
    benchmark.py compare  NAME --before SDK_A --after SDK_B --baseline BASELINE_NAME [--cases ...]
                          [--blocks N] [--skip-ncu]
    benchmark.py report   NAME

Run inside the development container with CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES
set to one physical GPU; the session uses that GPU only.
Everything goes to examples/simulation/scenarios/maritime/ship-sea-sar/data/output/NAME/. NAME is a new directory,
or an existing one to resume: a run whose run.json exists is not repeated.

- prepare: builds the case configs (the review builders plus the case edits); no GPU work.
- baseline: per config, the diagnostics-on run (M9; B1's max_paths_per_row probe), the timed
  repeats (M1, M2, M7), the ncu run (M3; twice for B2; with diagnostics on for B2, B4-moving
  and B5-p-a: the diagnostics-off check), the end-to-end run (M8) and, for B2, the cuda-gdb wait count (M5).
- compare: the alternating session (A B A B A B timed runs per config, one ncu
  run per state), then the tier, gain and regression evaluation against the before state.
  With --blocks N every run stops once N blocks are out; M1 is then the median of the
  N-1 steady intervals, M10 covers blocks 0..N-1, and no ncu run is made.
- report: aggregates NAME's runs into benchmark.json and tables.md.

The session waits for 20 s with no
compute process on its GPU before each run (idle resident pids in CURF_BENCH_RESIDENT_PIDS
excepted), and repeats a run another process shared, up to 10
times (then it is marked shared_gpu).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases  # noqa: E402
import kernels  # noqa: E402
import measure  # noqa: E402
import report  # noqa: E402

OUTPUT = cases.EXAMPLE / "data" / "output"
ROOT = cases.EXAMPLE.parents[4]
SHARED_RETRIES = 10
NOISY_RANGE = 0.05            # more repeats when the M1 range exceeds 5 % of the median
EXTRA_REPEATS = 2
DIAGNOSTICS_NCU = ("B2", "B4-moving", "B5-p-a")   # the diagnostics-off check
GDB_CONFIG = "B2"
GDB_LIMIT_S = 2 * 3600


# --- the session ------------------------------------------------------------------------------


class Session:
    """One output directory, its GPU monitor and its log."""

    def __init__(self, name: str):
        self.root = OUTPUT / name
        self.root.mkdir(parents=True, exist_ok=True)
        self.monitor: measure.GpuMonitor | None = None
        self.log_file = open(self.root / "session.log", "a")

    def log(self, message: str) -> None:
        line = f"{datetime.now().strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        self.log_file.write(line + "\n")
        self.log_file.flush()

    def start_gpu(self) -> None:
        self.monitor = measure.GpuMonitor()
        self.monitor.start()
        identity = self.monitor.identity()
        record_environment(self.root, identity)
        self.log(f"GPU {identity}; idle resident pids ignored: {sorted(measure.RESIDENT_PIDS) or 'none'}")

    def stop(self) -> None:
        if self.monitor is not None:
            self.monitor.stop()
        self.log_file.close()


def git(*arguments: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *arguments], capture_output=True, text=True).stdout.strip()


def record_environment(root: Path, identity: dict) -> None:
    path = root / "environment.json"
    environment = json.loads(path.read_text()) if path.exists() else {"sessions": []}
    environment["sessions"].append({
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gpu": identity,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
        "commit": git("rev-parse", "HEAD"),
        "status": git("status", "--short"),
        "ncu": subprocess.run(["ncu", "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1:],
    })
    path.write_text(json.dumps(environment, indent=1) + "\n")


def sdk_record(sdk: Path) -> dict:
    """The SDK's runner and plug-ins with their sha256 (the identity of a state)."""
    plugins = sorted((sdk / "lib/curf/plugins").glob("*.so"))
    return {"path": str(sdk), "runner_sha256": measure.sha256_file(sdk / "bin/curf-run"),
            "plugins": {p.name: measure.sha256_file(p) for p in plugins}}


def runner_command(sdk: Path, pipeline: Path, extra: list[str] = ()) -> list[str]:
    plugins = []
    for plugin in sorted((sdk / "lib/curf/plugins").glob("*.so")):
        plugins += ["--plugin", str(plugin)]
    return [str(sdk / "bin/curf-run"), str(pipeline), *plugins, *extra]


# --- configs ----------------------------------------------------------------------------------


def config_dir(root: Path, config: cases.Config) -> Path:
    return root / "configs" / config.key


def prepare_configs(session: Session, sdk: Path, configs: list[cases.Config], b1_paths: int | None) -> dict:
    """Builds every config once (with the before/baseline SDK's runner for the expansion)."""
    inputs = session.root / "inputs"
    cases.copy_inputs(inputs)
    records = {}
    for config in configs:
        out = config_dir(session.root, config)
        if (out / "case.json").exists() and not (config.key == "B1" and b1_paths and
                                                 json.loads((out / "case.json").read_text())["paths_per_row"] != b1_paths):
            records[config.key] = json.loads((out / "case.json").read_text())
            continue
        records[config.key] = cases.build(config, out, sdk / "bin/curf-run", inputs,
                                          b1_paths if config.key == "B1" else None)
        session.log(f"built {config.key} ({config.run}): {records[config.key]['blocks']} blocks")
    return records


def write_variant(session: Session, config: cases.Config, kind: str, run_dir: Path) -> tuple[Path, str, int]:
    """The run's pipeline.yaml (variant of the built config); returns it, its marker, blocks."""
    base = cases.load_yaml(config_dir(session.root, config) / "pipeline.yaml")
    pipeline = cases.variant(base, kind, run_dir / "raw")
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "pipeline.yaml"
    cases.write_yaml(path, pipeline)
    return path, cases.block_marker(pipeline), len(pipeline["execution"]["blocks"])


# ncu over a whole B2 or B3 run projects to about 20 h (about
# 25k launches per block), so their profiles stop once this many blocks are out; M3 is then
# block 1 .. N-1 and the setup phase and block 0 are reported apart.
NCU_STOP_AFTER_BLOCKS = {"B2": 2, "B3": 2}


# --- one run ----------------------------------------------------------------------------------


def run_once(session: Session, sdk: Path, config: cases.Config, state: str, label: str, variant: str,
             tool: str = "plain", keep_arrays: Path | None = None, extra: list[str] = (),
             stop_after: int | None = None) -> dict:
    """One measured run (repeated while another process shares the GPU). tool: plain | ncu."""
    run_dir = session.root / "runs" / state / config.key / label
    if (run_dir / "run.json").exists():
        return json.loads((run_dir / "run.json").read_text())
    case_json = config_dir(session.root, config) / "case.json"
    record = {}
    for attempt in range(1, SHARED_RETRIES + 1):
        if run_dir.exists():
            shutil.rmtree(run_dir)
        pipeline, marker, blocks = write_variant(session, config, variant, run_dir)
        command = runner_command(sdk, pipeline, extra)
        ncu_log = run_dir / "ncu.csv"
        if tool == "ncu":
            command = ["ncu", "--metrics", kernels.METRICS, "--cache-control", "none", "--clock-control", "none",
                       "--target-processes", "all", "--csv", "--page", "raw", "--print-units", "base",
                       "--print-kernel-base", "demangled", "--log-file", str(ncu_log), "stdbuf", "-oL", *command]
        else:
            command = ["stdbuf", "-oL", *command]
        quiet_s = session.monitor.wait_quiet()
        session.log(f"{state} {config.key} {label} start (quiet {quiet_s:.0f} s, attempt {attempt})")
        stop = NCU_STOP_AFTER_BLOCKS.get(config.key) if tool == "ncu" else stop_after
        result = measure.run_process(command, run_dir, marker, run_dir / "raw", blocks, stop_after_blocks=stop,
                                     stop_on_files=tool == "ncu")
        window = session.monitor.window(result.start, result.end)
        foreign = [pid for pid in window["pids"] if int(pid) not in result.own_pids]
        shared = bool(foreign)
        record = {"config": config.key, "case": config.case, "state": state, "label": label, "variant": variant,
                  "tool": tool, "sdk": str(sdk), "attempt": attempt, "shared_gpu": shared, "foreign_pids": foreign,
                  "quiet_wait_s": quiet_s, "blocks": blocks, "marker": marker, **result.to_json(),
                  "gpu": summarize_window(window)}
        session.log(f"{state} {config.key} {label} exit {result.exit_code} in {result.wall_s:.1f} s"
                     f"{' (shared GPU)' if shared else ''}")
        if not shared:
            break
    record.update(report.timing(record))
    record["outputs"] = collect_outputs(config, run_dir, case_json, keep_arrays, record.get("stopped_after_blocks"))
    if tool == "ncu" and (run_dir / "ncu.csv").exists():
        record["ncu"] = ncu_summary(run_dir / "ncu.csv", blocks, record.get("stopped_after_blocks"))
    (run_dir / "run.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def summarize_window(window: dict) -> dict:
    return {"pids": window["pids"], "app_samples": window["app_samples"],
            "sm_mhz_median": float(np.median(window["sm_mhz"])) if window["sm_mhz"] else None,
            "sm_mhz": window["sm_mhz"][::10], "power_w_median": float(np.median(window["power_w"])) if window["power_w"] else None,
            "used_before_mib": window["used_before_mib"], "peak_used_mib": window["peak_used_mib"],
            "peak_gib": (window["peak_used_mib"] - window["used_before_mib"]) / 1024.0}


def ncu_summary(csv_path: Path, blocks: int, limit_blocks: int | None = None) -> dict:
    """M3 from an ncu log; the launches are kept as launches.npz (names, seconds, clocks) and
    the log is deleted, so the groups can be recomputed without the CSV."""
    launches = kernels.parse(csv_path)
    kernels.save(launches, csv_path.with_name("launches.npz"))
    csv_path.unlink()
    return kernels.full_summary(launches, blocks, limit_blocks)


def collect_outputs(config: cases.Config, run_dir: Path, case_json: Path, keep_arrays: Path | None,
                    limit_blocks: int | None = None) -> dict:
    """M10: sha256 of every phase-history block file (B1-B4) or of the pose arrays (B5); the
    phase history kept as an array when asked; the raw records deleted. A stopped run counts
    only its first limit_blocks blocks (a later one may be partly written)."""
    raw = run_dir / "raw"
    out = {"files": {}}
    if not raw.exists():
        return out
    if config.kind == "pose":
        npz = cases.extract_poses(run_dir, case_json)
        with np.load(npz) as data:
            out["files"] = {key: report.array_sha256(data[key]) for key in sorted(data.files)}
        if keep_arrays is not None:
            keep_arrays.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(npz, keep_arrays.with_suffix(".npz"))
        npz.unlink()
    else:
        files = measure.signal_files(raw)
        if limit_blocks is not None:
            files = [f for f in files if int(f.name.split("-")[1]) < limit_blocks]
        out["files"] = {f.name: measure.sha256_file(f) for f in files}
        if keep_arrays is not None and files:
            keep_arrays.parent.mkdir(parents=True, exist_ok=True)
            np.save(keep_arrays.with_suffix(".npy"), np.concatenate([np.fromfile(f, dtype="<c8") for f in files]))
    (run_dir / "manifest.sha256").write_text("".join(f"{h}  {n}\n" for n, h in out["files"].items()))
    shutil.rmtree(raw)
    return out


# --- baseline ---------------------------------------------------------------------------------


def probe_b1(session: Session, sdk: Path, state: str, config: cases.Config, start_paths: int) -> int:
    """B1's max_paths_per_row: from start_paths, doubled after each work_limit refusal of the
    diagnostics-on run, up to 2^24 (run_review.sh's rule). The accepted run is the M9 run."""
    paths = start_paths
    while True:
        prepare_configs(session, sdk, [config], paths)
        label = "diagnostics"
        record = run_once(session, sdk, config, state, label, "diagnostics", extra=["--memory-plan"])
        stderr = (session.root / "runs" / state / config.key / label / "stderr.log").read_text(errors="replace")
        if record["exit_code"] == 0 or not cases.work_limited(stderr) or paths >= cases.B1_LAST_PATHS:
            return paths
        moved = session.root / "runs" / state / config.key / f"diagnostics.paths-{paths}"
        shutil.rmtree(moved, ignore_errors=True)
        (session.root / "runs" / state / config.key / label).rename(moved)
        session.log(f"B1 refused with work_limit at {paths} slots; doubling")
        paths *= 2


def timed_repeats(session: Session, sdk: Path, config: cases.Config, state: str, repeats: int,
                  arrays: Path | None) -> list[dict]:
    records = []
    for repeat in range(1, repeats + 1):
        keep = arrays / config.key if (arrays is not None and repeat == 1) else None
        records.append(run_once(session, sdk, config, state, f"timed-{repeat}", "timed", keep_arrays=keep))
    if report.noisy(records, NOISY_RANGE) and repeats == 3:
        session.log(f"{config.key}: M1 range above 5 % of the median; {EXTRA_REPEATS} more repeats")
        for repeat in range(repeats + 1, repeats + EXTRA_REPEATS + 1):
            records.append(run_once(session, sdk, config, state, f"timed-{repeat}", "timed"))
    return records


def run_baseline(args) -> None:
    session = Session(args.name)
    configs = cases.select(args.cases)
    skip = set(filter(None, (args.skip or "").split(",")))
    sdk = Path(args.sdk).resolve()
    state = "base"
    (session.root / "sdk-base.json").write_text(json.dumps(sdk_record(sdk), indent=1) + "\n")
    session.start_gpu()
    try:
        prepare_configs(session, sdk, [c for c in configs if c.key != "B1"], None)
        for config in configs:
            if config.key == "B1":
                paths = probe_b1(session, sdk, state, config, args.b1_paths or cases.B1_FIRST_PATHS)
                session.log(f"B1 max_paths_per_row frozen at {paths}")
            else:
                run_once(session, sdk, config, state, "diagnostics", "diagnostics", extra=["--memory-plan"])
            timed_repeats(session, sdk, config, state, args.repeats, session.root / "arrays")
            if "ncu" not in skip:
                run_once(session, sdk, config, state, "ncu", "timed", tool="ncu")
                if config.key == "B2":
                    run_once(session, sdk, config, state, "ncu-2", "timed", tool="ncu")
                if config.key in DIAGNOSTICS_NCU:
                    run_once(session, sdk, config, state, "ncu-diagnostics", "diagnostics", tool="ncu")
            if "e2e" not in skip and config.has_image:
                run_once(session, sdk, config, state, "end-to-end", "end_to_end")
            if "gdb" not in skip and config.key == GDB_CONFIG:
                gdb_count(session, sdk, config, state)
    finally:
        session.stop()
    report.write(session.root)


# --- compare ----------------------------------------------------------------------------------


def run_compare(args) -> None:
    """The alternating comparison: A B A B A B per config (5 each when either state is noisy),
    one ncu run per state, then the evaluation against the before state."""
    session = Session(args.name)
    configs = cases.select(args.cases)
    stop_after = args.blocks
    if stop_after is not None:
        session.log(f"short comparison: every run stops after {stop_after} blocks, no ncu")
    before, after = Path(args.before).resolve(), Path(args.after).resolve()
    baseline = OUTPUT / args.baseline
    (session.root / "sdk-before.json").write_text(json.dumps(sdk_record(before), indent=1) + "\n")
    (session.root / "sdk-after.json").write_text(json.dumps(sdk_record(after), indent=1) + "\n")
    # The same pipelines as the baseline (B1's frozen max_paths_per_row included).
    for config in configs:
        target = config_dir(session.root, config)
        if not target.exists():
            shutil.copytree(config_dir(baseline, config), target)
    cases.copy_inputs(session.root / "inputs", baseline / "inputs")
    session.start_gpu()
    try:
        for config in configs:
            stop_after = args.blocks if config.kind == "sar" and config.key != "B1" else None
            records = {"before": [], "after": []}
            for repeat in range(1, 4):
                for state, sdk in (("before", before), ("after", after)):
                    keep = session.root / "arrays" / state / config.key if repeat == 1 else None
                    records[state].append(run_once(session, sdk, config, state, f"timed-{repeat}", "timed",
                                                   keep_arrays=keep, stop_after=stop_after))
            if report.noisy(records["before"], NOISY_RANGE) or report.noisy(records["after"], NOISY_RANGE):
                for repeat in range(4, 4 + EXTRA_REPEATS):
                    for state, sdk in (("before", before), ("after", after)):
                        run_once(session, sdk, config, state, f"timed-{repeat}", "timed",
                                 stop_after=stop_after)
            if not args.skip_ncu and args.blocks is None:
                for state, sdk in (("before", before), ("after", after)):
                    run_once(session, sdk, config, state, "ncu", "timed", tool="ncu")
    finally:
        session.stop()
    evaluation = report.evaluate_attempt(session.root, baseline)
    (session.root / "attempt.json").write_text(json.dumps(evaluation, indent=1) + "\n")
    print(report.attempt_markdown(evaluation))


# --- M5 cross-check ---------------------------------------------------------------------------

GDB_SYMBOLS = ("cuStreamSynchronize", "cuStreamSynchronize_ptsz", "cuEventSynchronize", "cuCtxSynchronize",
               "cuMemcpy", "cuMemcpy_ptds", "cuMemcpyAsync", "cuMemcpyAsync_ptsz",
               "cuMemcpyHtoD_v2", "cuMemcpyHtoD_v2_ptds", "cuMemcpyDtoH_v2", "cuMemcpyDtoH_v2_ptds",
               "cuMemcpyDtoD_v2", "cuMemcpyDtoD_v2_ptds", "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync_v2_ptsz",
               "cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync_v2_ptsz", "cuMemcpyDtoDAsync_v2",
               "cuMemcpyDtoDAsync_v2_ptsz", "cuMemAlloc_v2", "cuMemFree_v2", "cuMemAllocAsync",
               "cuMemAllocAsync_ptsz", "cuMemFreeAsync", "cuMemFreeAsync_ptsz")
GDB_MARKS = ("curf::complex_scene::SceneCarriers::compute_poses", "curf::complex_scene::SceneCarriers::write")


def gdb_script(path: Path) -> None:
    """Counting breakpoints: one convenience counter per driver entry point, printed at each
    block mark (scene_sbr's compute_poses and write), so the per-block deltas come out."""
    lines = ["set pagination off", "set confirm off", "set breakpoint pending on",
             "set cuda break_on_launch none", "set print thread-events off"]
    for index, symbol in enumerate(GDB_SYMBOLS):
        lines += [f"set $n{index} = 0", f"break {symbol}", "commands", "silent", f"set $n{index} = $n{index} + 1",
                  "continue", "end"]
    counters = ",".join(f"$n{i}" for i in range(len(GDB_SYMBOLS)))
    formats = " ".join("%d" for _ in GDB_SYMBOLS)
    for mark in GDB_MARKS:
        lines += [f"break {mark}", "commands", "silent", f'printf "MARK {mark.split("::")[-1]} {formats}\\n", {counters}',
                  "continue", "end"]
    lines += ["run", f'printf "END {formats}\\n", {counters}', "quit"]
    path.write_text("\n".join(lines) + "\n")


def gdb_count(session: Session, sdk: Path, config: cases.Config, state: str) -> None:
    run_dir = session.root / "runs" / state / config.key / "cuda-gdb"
    if (run_dir / "run.json").exists():
        return
    pipeline, marker, blocks = write_variant(session, config, "timed", run_dir)
    command = runner_command(sdk, pipeline)
    script = run_dir / "count.gdb"
    gdb_script(script)
    session.monitor.wait_quiet()
    session.log(f"{state} {config.key} cuda-gdb wait count start")
    start = time.monotonic()
    with open(run_dir / "gdb.log", "w") as log:
        try:
            code = subprocess.run(["cuda-gdb", "-batch", "-x", str(script), "--args", *command], stdout=log,
                                  stderr=subprocess.STDOUT, timeout=GDB_LIMIT_S).returncode
        except subprocess.TimeoutExpired:
            code = None
    record = {"config": config.key, "state": state, "label": "cuda-gdb", "exit_code": code,
              "wall_s": time.monotonic() - start, "symbols": list(GDB_SYMBOLS),
              "counts": report.gdb_counts(run_dir / "gdb.log", GDB_SYMBOLS)}
    shutil.rmtree(run_dir / "raw", ignore_errors=True)
    (run_dir / "run.json").write_text(json.dumps(record, indent=1) + "\n")
    session.log(f"{state} {config.key} cuda-gdb exit {code} in {record['wall_s']:.0f} s")


# --- command line -----------------------------------------------------------------------------


def run_prepare(args) -> None:
    session = Session(args.name)
    configs = cases.select(args.cases)
    sdk = Path(args.sdk).resolve()
    records = prepare_configs(session, sdk, configs, args.b1_paths)
    for config in configs:
        base = cases.load_yaml(config_dir(session.root, config) / "pipeline.yaml")
        for kind in ("timed", "diagnostics") + (("end_to_end",) if config.has_image else ()):
            pipeline = cases.variant(base, kind, Path("/dev/null/raw"))
            stages = ",".join(pipeline["stages"])
            diagnostics = {n: m["params"].get("diagnostics") for n, m in pipeline["models"].items()
                           if m["type"] in cases.DIAGNOSTIC_TYPES}
            session.log(f"{config.key} {kind}: {records[config.key]['blocks']} blocks, marker "
                        f"{cases.block_marker(pipeline)}, outputs {pipeline['execution']['outputs']}, "
                        f"stages {stages}, diagnostics {diagnostics}")
    session.log_file.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("prepare", "baseline", "compare", "report"):
        p = sub.add_parser(mode)
        p.add_argument("name", help="output directory name under data/output/")
        p.add_argument("--cases", help="comma-separated configs or cases (default: all)")
        if mode in ("prepare", "baseline"):
            p.add_argument("--sdk", required=True, help="installed SDK (e.g. build/ss6-bench/install)")
            p.add_argument("--b1-paths", type=int, help="B1 max_paths_per_row to start from (default 2^17)")
        if mode == "baseline":
            p.add_argument("--repeats", type=int, default=3)
            p.add_argument("--skip", help="comma-separated: ncu, e2e, gdb")
        if mode == "compare":
            p.add_argument("--before", required=True)
            p.add_argument("--after", required=True)
            p.add_argument("--baseline", required=True, help="the baseline session name")
            p.add_argument("--skip-ncu", action="store_true")
            p.add_argument("--blocks", type=int,
                           help="stop every run after this many blocks (no ncu)")
    args = parser.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit() or \
            os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise SystemExit("run with CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES = one GPU")
    if args.mode == "prepare":
        run_prepare(args)
    elif args.mode == "baseline":
        run_baseline(args)
    elif args.mode == "compare":
        run_compare(args)
    else:
        report.write(OUTPUT / args.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
