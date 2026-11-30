# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Running one curf-run process and sampling it.

- Benchmark GPU: the one physical GPU CUDA_VISIBLE_DEVICES names (PCI bus order).
  A comparison runs wholly on one GPU.
- GpuMonitor: two nvidia-smi loops over the session on the benchmark GPU: its clocks, memory
  and power every 100 ms, and its compute processes every 20 ms. Each line is placed on the
  monotonic clock from nvidia-smi's own timestamp. Pids in CURF_BENCH_RESIDENT_PIDS (an
  idle resident context kept on the GPU) are recorded but neither block the
  quiet wait nor mark a run shared.
- run_process: starts the command (curf-run under stdbuf -oL, or under ncu), stamps each
  block's last output record on arrival (M1), polls the writer's block files every 1 ms (the
  cross-check) and records the process wall (M2).
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

GPU_INDEX = os.environ.get("CUDA_VISIBLE_DEVICES", "")
RESIDENT_PIDS = frozenset(p for p in os.environ.get("CURF_BENCH_RESIDENT_PIDS", "").split(",") if p)
QUIET_S = 20.0                 # no compute process for this long before a run
APPS_PERIOD_MS = 20
CLOCKS_PERIOD_MS = 100
FILE_POLL_S = 0.001


def wall_to_monotonic(stamp: str) -> float:
    """nvidia-smi's local timestamp (2026/11/06 23:16:37.883) on this process's monotonic clock."""
    wall = datetime.strptime(stamp.strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
    return wall - (time.time() - time.monotonic())


class GpuMonitor:
    """Session-long nvidia-smi sampling of the benchmark GPU."""

    def __init__(self, index: str = GPU_INDEX):
        self.index = index
        self.clocks: list[tuple[float, float, float, float]] = []  # (t, sm MHz, used MiB, W)
        self.apps: list[tuple[float, str, float]] = []             # (t, pid, used MiB)
        self.processes: list[subprocess.Popen] = []
        self.lock = threading.Lock()

    def identity(self) -> dict:
        fields = "name,pci.bus_id,uuid,driver_version,clocks.max.sm,memory.total"
        line = subprocess.run(["nvidia-smi", "-i", self.index, f"--query-gpu={fields}",
                               "--format=csv,noheader"], check=True, capture_output=True,
                              text=True).stdout.strip()
        return dict(zip(fields.split(","), (v.strip() for v in line.split(",")), strict=True))

    def start(self) -> None:
        self._loop(["--query-gpu=timestamp,clocks.sm,memory.used,power.draw",
                    "--format=csv,noheader,nounits", "-lms", str(CLOCKS_PERIOD_MS)], self._clock_line)
        self._loop(["--query-compute-apps=timestamp,pid,used_memory",
                    "--format=csv,noheader,nounits", "-lms", str(APPS_PERIOD_MS)], self._app_line)

    def _loop(self, arguments: list[str], parse) -> None:
        process = subprocess.Popen(["stdbuf", "-oL", "nvidia-smi", "-i", self.index, *arguments],
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.processes.append(process)

        def read() -> None:
            for line in process.stdout:
                try:
                    parse(line)
                except ValueError:
                    pass  # a header, a "No data" line or a partial line

        threading.Thread(target=read, daemon=True).start()

    def _clock_line(self, line: str) -> None:
        stamp, sm, used, power = (v.strip() for v in line.split(","))
        with self.lock:
            self.clocks.append((wall_to_monotonic(stamp), float(sm), float(used), float(power)))

    def _app_line(self, line: str) -> None:
        stamp, pid, used = (v.strip() for v in line.split(","))
        if pid in RESIDENT_PIDS:
            return
        with self.lock:
            self.apps.append((wall_to_monotonic(stamp), pid, float(used)))

    def alive(self) -> bool:
        return all(p.poll() is None for p in self.processes)

    def stop(self) -> None:
        for process in self.processes:
            process.terminate()
        for process in self.processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()

    def wait_quiet(self, quiet_s: float = QUIET_S, poll_s: float = 0.5) -> float:
        """Blocks until no compute process was seen for quiet_s; returns the time waited."""
        start = time.monotonic()
        time.sleep(1.0)  # let the loops report
        while True:
            if not self.alive():
                raise RuntimeError("the nvidia-smi monitor stopped")
            now = time.monotonic()
            with self.lock:
                last = self.apps[-1][0] if self.apps else -float("inf")
            if now - last >= quiet_s and now - start >= quiet_s:
                return now - start
            time.sleep(poll_s)

    def window(self, start: float, end: float) -> dict:
        """The samples between start and end: distinct compute pids, clocks, memory, power."""
        with self.lock:
            apps = [a for a in self.apps if start <= a[0] <= end]
            clocks = [c for c in self.clocks if start <= c[0] <= end]
            before = [c for c in self.clocks if c[0] < start]
        idle_used = before[-1][2] if before else (clocks[0][2] if clocks else 0.0)
        return {
            "pids": sorted({a[1] for a in apps}),
            "app_samples": len(apps),
            "sm_mhz": [c[1] for c in clocks],
            "used_mib": [c[2] for c in clocks],
            "power_w": [c[3] for c in clocks],
            "used_before_mib": idle_used,
            "peak_used_mib": max((c[2] for c in clocks), default=idle_used),
        }


@dataclass
class ProcessResult:
    """One process: its command, exit code, wall interval and per-block stamps."""

    command: list[str]
    exit_code: int
    start: float                   # monotonic, just before Popen
    end: float                     # monotonic, after the process exited
    block_times: dict[int, float] = field(default_factory=dict)   # block index -> stamp (M1)
    file_times: dict[int, float] = field(default_factory=dict)    # block index -> file seen
    stopped_after_blocks: int | None = None
    own_pids: set[int] = field(default_factory=set)               # the process and its children

    @property
    def wall_s(self) -> float:
        return self.end - self.start

    def to_json(self) -> dict:
        return {"command": self.command, "exit_code": self.exit_code, "wall_s": self.wall_s,
                "block_s": {str(k): v - self.start for k, v in sorted(self.block_times.items())},
                "file_s": {str(k): v - self.start for k, v in sorted(self.file_times.items())},
                "stopped_after_blocks": self.stopped_after_blocks}


def watch_files(raw_dir: Path, blocks: int, out: dict[int, float], done: threading.Event,
                on_block=None) -> None:
    """The arrival of each block's phase-history file, polled every 1 ms, in block order."""
    block = 0
    while block < blocks and not done.is_set():
        if (raw_dir / f"block-{block}-signal-data.c64le").exists():
            out[block] = time.monotonic()
            block += 1
            if on_block is not None:
                on_block()
            continue
        time.sleep(FILE_POLL_S)


def watch_children(pid: int, out: set[int], done: threading.Event) -> None:
    """The process tree's pids (nvidia-smi lists host pids; this container shares them), so a
    compute process outside the tree marks the run as shared."""
    out.add(pid)
    while not done.is_set():
        out.update(child_pids(pid))
        time.sleep(0.2)


def child_pids(pid: int) -> list[int]:
    try:
        text = Path(f"/proc/{pid}/task/{pid}/children").read_text()
    except OSError:
        return []
    found = [int(p) for p in text.split()]
    return found + [g for c in found for g in child_pids(c)]


def run_process(command: list[str], run_dir: Path, marker: str, raw_dir: Path | None, blocks: int,
                stop_after_blocks: int | None = None, env: dict | None = None,
                stop_on_files: bool = False) -> ProcessResult:
    """Run command with stdout line-buffered into run_dir/stdout.log and stderr into
    run_dir/stderr.log, stamping each block's `marker` record on arrival. With
    stop_after_blocks the process tree gets SIGINT once that many blocks are out (the ncu
    reduction and the short comparisons), counted from the marker records;
    with stop_on_files also from the block files, whichever is first (under ncu the records
    can stay in a pipe buffer)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    result = ProcessResult(command, -1, 0.0, 0.0)
    done = threading.Event()
    stop_lock = threading.Lock()
    process = None

    def maybe_stop() -> None:
        if stop_after_blocks is None or process is None:
            return
        with stop_lock:
            count = max(len(result.block_times), len(result.file_times) if stop_on_files else 0)
            if count >= stop_after_blocks and result.stopped_after_blocks is None:
                result.stopped_after_blocks = stop_after_blocks
                # The tree's leaves first (curf-run under ncu); a plain run is the process itself.
                for pid in child_pids(process.pid)[::-1] or [process.pid]:
                    try:
                        os.kill(pid, signal.SIGINT)
                    except ProcessLookupError:
                        pass

    poller = None
    if raw_dir is not None:
        poller = threading.Thread(target=watch_files, args=(raw_dir, blocks, result.file_times, done, maybe_stop),
                                  daemon=True)
    with open(run_dir / "stdout.log", "w") as stdout_log, open(run_dir / "stderr.log", "w") as stderr_log:
        result.start = time.monotonic()
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr_log, text=True,
                                   bufsize=1, env=env)
        if poller is not None:
            poller.start()
        threading.Thread(target=watch_children, args=(process.pid, result.own_pids, done), daemon=True).start()
        for line in process.stdout:
            stamp = time.monotonic()
            stdout_log.write(line)
            if not line.startswith("{"):
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("output") == marker and "block_index" in record:
                result.block_times[int(record["block_index"])] = stamp
                maybe_stop()
        result.exit_code = process.wait()
        result.end = time.monotonic()
    done.set()
    if poller is not None:
        poller.join(timeout=5)
    return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def signal_files(raw_dir: Path) -> list[Path]:
    """The phase-history block files in block order."""
    files = list(raw_dir.glob("block-*-signal-data.c64le"))
    return sorted(files, key=lambda p: int(p.name.split("-")[1]))
