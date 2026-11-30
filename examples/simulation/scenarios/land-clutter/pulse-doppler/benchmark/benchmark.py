# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Land-clutter benchmark at the design point: time, memory and block size.

Measures curf.land_clutter.clutter under a stationary and an airborne pulse-Doppler radar at
about 25,000, 100,000 and 400,000 patches per transmission (scenario files in this
directory). Performance is measured, not optimized.

Usage, from the repository root inside the development container, with
CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES set to one physical GPU index::

    python examples/simulation/scenarios/land-clutter/pulse-doppler/benchmark/benchmark.py \\
        --sdk SDK_PREFIX --run RUN_NAME

The script runs curf-run itself.
Before each run it waits until no other process uses that GPU; a run during which another
process appeared on it is repeated. Everything goes beneath
``examples/simulation/scenarios/land-clutter/pulse-doppler/data/output/RUN_NAME/``: the generated
configs, per-run logs, the ncu CSV files and ``benchmark.json``. The raw and detection
outputs are deleted at the end unless ``--keep-outputs`` is given.

Runs:

- ``pd``: the full PD chain (simulation, receiver, compression, beamforming for the
  array, range-Doppler, CFAR), one CPI of 64 pulses, one block. Wall time, peak device
  memory, the memory plan (stationary), and with ncu the GPU time of every kernel,
  grouped by stage.
- ``sim``: the same scenario expanded with eleven CPIs' worth of pulses (704) in blocks
  of 64, with the PD processing stages removed (PD processing needs the whole
  collection in one block): the steady time per block, from the times at which the raw
  writer's block files appear (polled every 0.2 ms).
- ``cpi``: the stationary 100k case with 16 to 256 pulses per CPI: planned device memory.
- ``planner``: the stationary 100k simulation chain with 512 pulses and an automatic
  block size under device budgets of 0.5 to 16 GiB: the block size the planner chooses.
"""

import argparse
import csv
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(ROOT / "examples/common/pipeline"))
sys.path.insert(0, str(EXAMPLE))
import curf_pipeline as pipeline  # noqa: E402
import ground_clutter  # noqa: E402

SCENARIOS = {"stationary": HERE / "stationary-pd.yaml", "airborne": HERE / "airborne-pd.yaml"}
# Stationary: outer range of the 90 degree sector (automatic 15 m grid). Airborne: patch
# spacing over the 12 km half disc.
STATIONARY_RANGE_M = {"25k": 2725.0, "100k": 5376.0, "400k": 10717.0}
AIRBORNE_SPACING_M = {"25k": 95.0, "100k": 47.5, "400k": 23.75}
SIZES = ("25k", "100k", "400k")
SIM_PULSES = 704  # 11 blocks of 64
CPI_PULSES = (16, 32, 64, 128, 256)
PLANNER_PULSES = 512
PLANNER_BUDGETS_GIB = (0.5, 1, 2, 4, 16)
GIB = 1 << 30
NCU_METRICS = "gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum"
PD_TYPES = (
    "curf.dsp_pc_rd.",
    "curf.dsp_cfar.",
    "curf.dsp_mti.",
    "curf.dsp_beamforming.",
    "curf.dsp_cluster.",
    "curf.signal_io.detection_writer",
)

# Kernel name fragment -> stage, first match wins.
STAGES = (
    ("statistic_kernel", "clutter prepare"),
    ("land_clutter::", "clutter evaluate"),
    ("cache_row", "schedule"),
    ("cache_array", "schedule"),
    ("direction_kernel", "scatter projection"),
    ("projection_kernel", "scatter projection"),
    ("field_kernel", "scatter projection"),
    ("propagation", "scatter projection"),
    ("thermal_kernel", "receiver"),
    ("effect", "receiver"),
    ("td_", "synthesis"),
    ("fd_", "synthesis"),
    ("prepare_carriers", "synthesis"),
    ("sum_kernel", "synthesis"),
    ("sum_rows", "synthesis"),
    ("history_", "synthesis"),
    ("direct_", "synthesis"),
    ("DeviceRadixSort", "synthesis"),
    ("sample_kernel", "synthesis"),
    ("spectrum_kernel", "synthesis"),
    ("dsp::", "PD processing"),
    ("vector_fft", "PD processing"),
    ("matx::", "PD processing"),
    ("pc_rd", "PD processing"),
)


def stage_of(name, grid, seen):
    """The stage of a kernel launch.

    Each module warms up every kernel once with a one-thread-block launch, so the first
    such launch of a kernel name is a warm-up; later one-block launches (cache_row, one per
    pulse row) are that stage's work. `seen` holds the kernel names already launched and is
    updated."""
    first = name not in seen
    seen.add(name)
    if first and grid == "(1, 1, 1)" and "statistic_kernel" not in name:
        return "warm-up launches"
    for fragment, stage in STAGES:
        if fragment in name:
            return stage
    return "other"


def parent_pid(pid):
    """The parent of a process, or None when it has exited."""
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
    except (OSError, ValueError, IndexError):
        return None


class GpuWatch:
    """Samples the benchmark GPU's compute processes every 20 ms while a run is active.

    A process is the run's own only when its PID is the launched process (`owner`) or a
    descendant of it (ncu's target). Every other process counts as foreign, including
    another curf-run from the same SDK, so the run is repeated; if the PIDs nvidia-smi
    reports cannot be mapped to this container's processes, every run is flagged rather
    than matched by name. While a process starts or exits nvidia-smi may report it as
    "[No data]"; such a sample counts as foreign only if its PID was never seen as the
    run's own.
    """

    def __init__(self, bus_id):
        self.bus_id, self.owner = bus_id, None
        self.peak_mib, self.own_pids, self.unnamed, self.named = 0, set(), set(), set()
        self.process = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_bus_id,pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
                "-lms",
                "20",
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        for line in self.process.stdout:
            fields = [f.strip() for f in line.split(",")]
            if len(fields) < 4 or fields[0] != self.bus_id:
                continue
            pid = int(fields[1]) if fields[1].isdigit() else -1
            own = self.owner is not None and self._descends(pid)
            if own:
                self.own_pids.add(pid)
                if fields[3].isdigit():
                    self.peak_mib = max(self.peak_mib, int(fields[3]))
            elif fields[2].startswith("["):
                self.unnamed.add((pid, fields[2]))
            else:
                self.named.add(f"{fields[1]} {fields[2]}")

    def _descends(self, pid):
        """Whether `pid` is the launched process or one of its descendants."""
        for _ in range(8):
            if pid is None or pid <= 1:
                return False
            if pid == self.owner:
                return True
            pid = parent_pid(pid)
        return False

    @property
    def foreign(self):
        """Processes on the benchmark GPU that were not the run's own."""
        unnamed = {f"{pid} {name}" for pid, name in self.unnamed if pid not in self.own_pids}
        return self.named | unnamed

    def stop(self):
        """Stop sampling."""
        self.process.terminate()
        self.process.wait()
        self.thread.join(timeout=5)


def physical_gpu():
    """The one physical GPU index that CUDA_VISIBLE_DEVICES names (PCI bus order), or None."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID" or not visible.isdigit():
        return None
    return int(visible)


PHYSICAL_GPU = physical_gpu()


def gpu_identity():
    """Name, PCI bus ID and UUID of the benchmark GPU (nvidia-smi enumerates in bus order)."""
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(PHYSICAL_GPU),
            "--query-gpu=name,pci.bus_id,uuid,memory.total",
            "--format=csv,noheader",
        ],
        text=True,
    )
    name, bus_id, uuid, total = (f.strip() for f in text.strip().split(","))
    return {"name": name, "bus_id": bus_id, "uuid": uuid, "memory_total": total}


def gpu_processes(bus_id):
    """Compute processes on the benchmark GPU now."""
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_bus_id,pid,process_name",
            "--format=csv,noheader",
        ],
        text=True,
    )
    return [line for line in text.splitlines() if line.split(",")[0].strip() == bus_id]


def wait_idle(bus_id, quiet_s=20.0, limit_s=7200):
    """Wait until no process has used the benchmark GPU for `quiet_s`; return the seconds waited."""
    start = time.monotonic()
    quiet_since = start
    while time.monotonic() - quiet_since < quiet_s:
        if gpu_processes(bus_id):
            quiet_since = time.monotonic()
        if time.monotonic() - start > limit_s:
            raise RuntimeError(f"GPU {PHYSICAL_GPU} stayed busy: {gpu_processes(bus_id)}")
        time.sleep(1)
    return time.monotonic() - start


class BlockWatch:
    """Records when each block file of a writer directory appears (polled every 0.2 ms)."""

    def __init__(self, directory):
        self.directory, self.seen, self.active = directory, {}, True
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()

    def _poll(self):
        while self.active:
            now = time.perf_counter()
            try:
                names = os.listdir(self.directory)
            except FileNotFoundError:
                names = []
            for name in names:
                if name.startswith("block-") and name not in self.seen:
                    self.seen[name] = now
            time.sleep(0.0002)

    def stop(self):
        """Stop polling; return the block appearance times in block order."""
        self.active = False
        self.thread.join(timeout=5)
        return [self.seen[k] for k in sorted(self.seen, key=lambda n: int(n[6:].split(".")[0]))]


class Bench:
    """Runs curf-run cases on an exclusive GPU and collects the measurements."""

    def __init__(self, sdk, out):
        self.sdk = Path(sdk).resolve()
        self.runner = self.sdk / "bin/curf-run"
        self.plugins = pipeline.plugins_from_sdk(self.sdk)
        self.out = out
        self.gpu = gpu_identity()
        self.waited_s = 0.0
        self.repeats = []

    def command(self, config, extra=()):
        """curf-run with every installed plugin."""
        command = [str(self.runner), str(config)]
        for plugin in self.plugins:
            command += ["--plugin", str(plugin)]
        return command + list(extra)

    def expand(self, scenario, path):
        """Write the scenario's expanded pipeline config to `path`."""
        result = subprocess.run(
            self.command(scenario, ["--expand", str(path)]),
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"expansion of {scenario} failed:\n{result.stderr[-3000:]}")
        return pipeline.load_yaml(path)

    def run(
        self,
        name,
        config,
        output_dir,
        memory_plan=False,
        profile=False,
        blocks=None,
        allow_failure=False,
    ):
        """One exclusive run; returns its measurements (repeated if the GPU was shared).

        `output_dir` holds the run's writer outputs; a repeat deletes it first. `blocks`
        is a writer directory whose block files are timed.
        """
        for _attempt in range(10):
            shutil.rmtree(output_dir, ignore_errors=True)
            self.waited_s += wait_idle(self.gpu["bus_id"])
            result = self._run_once(name, config, memory_plan, profile, blocks, allow_failure)
            if not result["foreign_processes"]:
                return result
            self.repeats.append({"run": name, "foreign": result["foreign_processes"]})
            print(
                f"  {name}: another process used GPU {PHYSICAL_GPU} "
                f"({result['foreign_processes']}); repeating",
                flush=True,
            )
        result["shared_gpu"] = True
        return result

    def _run_once(self, name, config, memory_plan, profile, blocks, allow_failure):
        logs = self.out / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        extra = ["--memory-plan"] if memory_plan else []
        command = self.command(config, extra)
        ncu_csv = self.out / "ncu" / f"{name}.csv"
        if profile:
            ncu_csv.parent.mkdir(parents=True, exist_ok=True)
            command = [
                "ncu",
                "--metrics",
                NCU_METRICS,
                "--csv",
                "--cache-control",
                "none",
                "--clock-control",
                "none",
                "--log-file",
                str(ncu_csv),
            ] + command
        watch = GpuWatch(self.gpu["bus_id"])
        block_watch = BlockWatch(blocks) if blocks else None
        start = time.perf_counter()
        with (
            (logs / f"{name}.stdout").open("w") as stdout,
            (logs / f"{name}.stderr").open("w") as stderr,
        ):
            process = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr)
            watch.owner = process.pid
            code = process.wait()
        wall = time.perf_counter() - start
        watch.stop()
        block_times = block_watch.stop() if block_watch else []
        stderr_text = (logs / f"{name}.stderr").read_text()
        if code != 0 and not allow_failure:
            raise RuntimeError(f"{name} exited {code}:\n{stderr_text[-3000:]}")
        result = {
            "exit_code": code,
            "wall_s": wall,
            "peak_device_mib": watch.peak_mib,
            "foreign_processes": sorted(watch.foreign),
        }
        if block_watch:
            result["blocks"] = len(block_times)
            result["first_block_s"] = block_times[0] - start if block_times else None
            result["block_intervals_s"] = [
                b - a for a, b in zip(block_times[:-1], block_times[1:], strict=True)
            ]
        plans = [line for line in stderr_text.splitlines() if '"memory_plan"' in line]
        if plans:
            result["memory_plan"] = json.loads(plans[-1])["memory_plan"]
        if profile:
            result["stages"] = stage_times(ncu_csv)
        return result


def stage_times(path):
    """Per-stage GPU time (ms), launches and DRAM bytes from an ncu CSV log."""
    rows = [row for row in csv.reader(path.open()) if len(row) > 10]
    header, rows = rows[0], rows[1:]
    column = {key: header.index(key) for key in ("ID", "Kernel Name", "Grid Size")}
    metric, unit, value = (
        header.index("Metric Name"),
        header.index("Metric Unit"),
        header.index("Metric Value"),
    )
    launches = defaultdict(dict)
    for row in rows:
        launch = launches[row[column["ID"]]]
        launch["name"], launch["grid"] = row[column["Kernel Name"]], row[column["Grid Size"]]
        number = float(row[value].replace(",", ""))
        scale = {"ns": 1e-6, "us": 1e-3, "usecond": 1e-3, "ms": 1.0, "msecond": 1.0}
        if row[metric] == "gpu__time_duration.sum":
            launch["ms"] = number * scale.get(row[unit], 1e-6)
        else:
            factor = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9}.get(row[unit], 1)
            launch[row[metric]] = number * factor
    stages = defaultdict(
        lambda: {"ms": 0.0, "launches": 0, "dram_read_mb": 0.0, "dram_write_mb": 0.0}
    )
    seen = set()
    for _, launch in sorted(launches.items(), key=lambda item: int(item[0])):
        stage = stages[stage_of(launch["name"], launch["grid"], seen)]
        stage["ms"] += launch.get("ms", 0.0)
        stage["launches"] += 1
        stage["dram_read_mb"] += launch.get("dram__bytes_read.sum", 0.0) / 1e6
        stage["dram_write_mb"] += launch.get("dram__bytes_write.sum", 0.0) / 1e6
    return dict(stages)


def patch_count(doc):
    """Exact patch count of the scenario's single annulus region (the lattice rule)."""
    region = doc["clutter"]["regions"][0]
    spacing = region.get("patch_spacing_m", "auto")
    if spacing == "auto":
        spacing = ground_clutter.C / (2.0 * doc["radar"]["waveform"]["bandwidth"])
    return int(ground_clutter.annulus_patches(region, float(spacing))[0].size)


def scenario(platform, size, out_dir, pulses=64, wind=None):
    """A benchmark scenario document for a platform and patch-count size."""
    doc = pipeline.load_yaml(SCENARIOS[platform])
    region = doc["clutter"]["regions"][0]
    if platform == "stationary":
        region["shape"]["annulus"]["range_m"][1] = STATIONARY_RANGE_M[size]
    else:
        region["patch_spacing_m"] = AIRBORNE_SPACING_M[size]
    if wind is not None:
        region["wind_mps"] = wind
    patches = patch_count(doc)
    doc["clutter"]["max_patches"] = int(math.ceil(1.01 * patches))
    doc["radar"]["pulses"] = pulses
    doc["output"]["dir"] = str(out_dir)
    return doc, patches


def write(path, doc):
    """Write a YAML document."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def simulation_only(expanded, memory_plan, writers=True):
    """Drop the PD processing stages (and the writers unless `writers`) and their flows.

    The memory plan is set to `memory_plan`, or removed when it is None.
    """
    stages = expanded["stages"]
    types = PD_TYPES if writers else PD_TYPES + ("curf.signal_io.", "curf.simulation.io.")
    dropped = [name for name, stage in stages.items() if stage["type"].startswith(types)]
    for name in dropped:
        del stages[name]
    expanded["flows"] = [
        flow
        for flow in expanded["flows"]
        if not any(endpoint.split(".")[0] in dropped for endpoint in flow)
    ]
    if memory_plan is None:
        expanded["execution"].pop("memory_plan", None)
    else:
        expanded["execution"]["memory_plan"] = memory_plan
    return expanded


def plan_summary(plan, patches):
    """The memory plan's headline numbers and the clutter model's resident bytes."""
    clutter = [
        row["resident_device"]
        for row in plan["contributions"]
        if row["model"] is not None and row["resident_device"] >= 24 * patches
    ]
    nodes = {
        row["node"]: {
            "private": row["selected_private_device"],
            "slot": row["slot_device"],
            "resident": row["resident_device"],
        }
        for row in plan["contributions"]
        if row["node"] is not None
    }
    return {
        "windows": plan["windows"],
        "transmissions": plan["transmissions"],
        "slots": plan["slots"],
        "device_budget": plan["device_budget"],
        "device_required": plan["device_required"],
        "device_reserved": plan["device_reserved"],
        "clutter_resident_device": clutter[0] if len(clutter) == 1 else None,
        "node_device": nodes,
    }


def main():
    """Run every benchmark case and write benchmark.json."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sdk", type=Path, required=True, help="installed cuRF SDK prefix")
    parser.add_argument("--run", required=True, help="run name beneath data/output")
    parser.add_argument("--keep-outputs", action="store_true")
    parser.add_argument("--skip-ncu", action="store_true", help="no ncu stage profiles")
    parser.add_argument(
        "--resume", action="store_true", help="keep the cases already in benchmark.json"
    )
    parser.add_argument(
        "--reprofile",
        action="store_true",
        help="recompute the stage profiles of an existing run from its ncu logs, then exit",
    )
    args = parser.parse_args()
    if args.reprofile:
        summary = EXAMPLE / "data/output" / args.run / "benchmark.json"
        report = json.loads(summary.read_text())
        for name, entry in report["pd"].items():
            if "profile" in entry:
                entry["profile"] = stage_times(summary.parent / "ncu" / f"{name}-ncu.csv")
        summary.write_text(json.dumps(report, indent=2) + "\n")
        return
    if PHYSICAL_GPU is None:
        parser.error(
            "run with CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES set to one physical"
            " GPU index: the GPU watch covers that GPU only"
        )
    out = EXAMPLE / "data/output" / args.run
    out.mkdir(parents=True, exist_ok=args.resume)
    configs, outputs = out / "configs", out / "outputs"
    summary = out / "benchmark.json"

    bench = Bench(args.sdk, out)
    report = {"pd": {}, "sim": {}, "cpi": {}, "planner": {}, "repeated_runs": []}
    if args.resume and summary.exists():
        report.update(json.loads(summary.read_text()))
    report.update(
        gpu=bench.gpu,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        sdk=str(bench.sdk),
    )
    bench.repeats = report["repeated_runs"]
    print(f"GPU {PHYSICAL_GPU}: {bench.gpu}", flush=True)

    def save():
        report["gpu_wait_s"] = report.get("gpu_wait_s", 0.0) + bench.waited_s
        bench.waited_s = 0.0
        summary.write_text(json.dumps(report, indent=2) + "\n")

    cases = [(p, s, None) for p in ("stationary", "airborne") for s in SIZES]
    cases.append(("stationary", "100k", "off"))
    profiled = {
        ("stationary", "100k", None),
        ("stationary", "100k", "off"),
        ("airborne", "100k", None),
        ("stationary", "400k", None),
        ("airborne", "400k", None),
    }
    for platform, size, wind in cases:
        name = f"{platform}-{size}" + ("-wind-off" if wind else "")
        if name in report["pd"] and name in report["sim"]:
            continue
        doc, patches = scenario(platform, size, outputs / name, wind=wind)
        path = write(configs / f"{name}.yaml", doc)
        planned = platform == "stationary"
        entry = {"patches": patches, "rows_per_block": 64 + (platform == "airborne")}
        entry["run"] = bench.run(name, path, outputs / name, memory_plan=planned)
        if planned:
            entry["plan"] = plan_summary(entry["run"].pop("memory_plan"), patches)
        if (platform, size, wind) in profiled and not args.skip_ncu:
            doc["output"]["dir"] = str(outputs / f"{name}-ncu")
            profile_path = write(configs / f"{name}-ncu.yaml", doc)
            entry["profile"] = bench.run(
                f"{name}-ncu", profile_path, outputs / f"{name}-ncu", profile=True
            )["stages"]
        report["pd"][name] = entry
        print(f"  pd {name}: {patches} patches, {entry['run']['wall_s']:.2f} s", flush=True)

        # Simulation chain only, eleven CPIs' worth of pulses in blocks of 64.
        doc_sim, _ = scenario(platform, size, outputs / f"{name}-sim", SIM_PULSES, wind)
        doc_sim.setdefault("execution", {})["pulses_per_block"] = 64
        scenario_path = write(configs / f"{name}-sim-scenario.yaml", doc_sim)
        expanded = bench.expand(scenario_path, configs / f"{name}-sim-expanded.yaml")
        memory_plan = expanded["execution"].get("memory_plan")
        sim_path = write(configs / f"{name}-sim.yaml", simulation_only(expanded, memory_plan))
        run = bench.run(
            f"{name}-sim",
            sim_path,
            outputs / f"{name}-sim",
            memory_plan=memory_plan is not None,
            blocks=outputs / f"{name}-sim" / "raw",
        )
        intervals = run["block_intervals_s"]
        run["block_s"] = statistics.median(intervals) if intervals else None
        run["block_mean_s"] = statistics.fmean(intervals) if intervals else None
        if "memory_plan" in run:
            run["plan"] = plan_summary(run.pop("memory_plan"), patches)
        report["sim"][name] = run
        save()
        print(f"  sim {name}: block {run['block_s']}", flush=True)

    for pulses in CPI_PULSES:
        name = f"stationary-100k-cpi{pulses}"
        if str(pulses) in report["cpi"]:
            continue
        doc, patches = scenario("stationary", "100k", outputs / name, pulses)
        run = bench.run(
            name, write(configs / f"{name}.yaml", doc), outputs / name, memory_plan=True
        )
        run["plan"] = plan_summary(run.pop("memory_plan"), patches)
        report["cpi"][str(pulses)] = run
        save()
        print(f"  cpi {pulses}: {run['plan']['device_required'] / GIB:.3f} GiB", flush=True)

    # The simulation chain without writers (the signal writer does not partition a
    # block, which pins the block to maximum_windows): every remaining stage
    # partitions, so the planner may choose any divisor of the collection.
    doc, patches = scenario("stationary", "100k", outputs / "planner", PLANNER_PULSES)
    scenario_path = write(configs / "planner-scenario.yaml", doc)
    expanded = bench.expand(scenario_path, configs / "planner-expanded.yaml")
    for budget in PLANNER_BUDGETS_GIB:
        name = f"planner-{budget:g}gib"
        if f"{budget:g}" in report["planner"]:
            continue
        config = simulation_only(
            json.loads(json.dumps(expanded)),
            {"pulses_per_block": 0, "maximum_windows": PLANNER_PULSES},
            writers=False,
        )
        config["execution"]["device_budget_bytes"] = int(budget * GIB)
        run = bench.run(
            name,
            write(configs / f"{name}.yaml", config),
            outputs / name,
            memory_plan=True,
            allow_failure=True,
        )
        if "memory_plan" in run:
            plan = run.pop("memory_plan")
            run["plan"] = (
                plan_summary(plan, patches)
                if run["exit_code"] == 0
                else {
                    key: plan[key]
                    for key in ("windows", "device_budget", "device_required", "shortfall")
                }
            )
        report["planner"][f"{budget:g}"] = run
        save()
        windows = run.get("plan", {}).get("windows")
        print(f"  planner {budget:g} GiB: exit {run['exit_code']}, {windows} windows", flush=True)

    report["gpu_processes_after"] = gpu_processes(bench.gpu["bus_id"])
    save()

    if not args.keep_outputs:
        shutil.rmtree(outputs, ignore_errors=True)
    print(f"wrote {summary}")


if __name__ == "__main__":
    main()
