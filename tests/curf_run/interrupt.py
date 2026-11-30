# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Interrupt curf-run --overlap mid-collection and check how it ends.

Usage: interrupt.py SDK_PREFIX REPOSITORY_ROOT WORK_DIR

Each run uses real-time pacing at 0.5 blocks per second, so the signal arrives
after the first block was printed and before the collection ends. The run must
exit 130, and each stage that refuses the incomplete collection at close is
logged once as a consequence of the interrupt. The PD run sends SIGINT with
its CPI cut into four blocks, and its signal and detection writers must leave
manifest.partial with "complete":false and no manifest.json; the SAR run sends
SIGTERM, and its block writer, which reports the stop as its close error, must
leave manifest.partial incomplete.
"""

import os
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path

PD = "examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml"
SAR = "examples/simulation/scenarios/sar/spotlight/config/sar-fd.yaml"
PREFIX = "after interrupt: "
# Seconds to wait for the first block, then for the exit after the signal.
FIRST_BLOCK_TIMEOUT = 120
EXIT_TIMEOUT = 60


def pd_blocks():
    """pd.yaml's 32-window CPI in four blocks of eight windows."""
    blocks = []
    for index in range(4):
        blocks.append(
            f"{{block_index: {index}, window_begin: {8 * index}, window_count: 8, "
            "epoch_gps_ns: 1400000000000000000, scenario_id: 202, receiver_id: 7, presence: 0, "
            "scene_version: 3, provenance_hash: 4660}"
        )
    return "[" + ", ".join(blocks) + "]"


def interrupt(sdk, root, config, sets, signal_number):
    """Run config, send the signal after the first printed block; return (code, stderr)."""
    command = ["stdbuf", "-oL", str(sdk / "bin" / "curf-run"), config, "--overlap"]
    for plugin in sorted((sdk / "lib" / "curf" / "plugins").glob("*.so")):
        command += ["--plugin", str(plugin)]
    sets += [
        "execution.pacing=real_time",
        "execution.replay_rate_hz=0.5",
        "execution.host_memory_budget=268435456",
    ]
    for value in sets:
        command += ["--set", value]
    process = subprocess.Popen(
        command,
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    stderr = []
    reader = threading.Thread(target=lambda: stderr.append(process.stderr.read()))
    reader.start()
    first = threading.Event()

    def wait_for_block():
        for line in process.stdout:
            if line.startswith('{"run_id"'):
                first.set()
        first.set()

    threading.Thread(target=wait_for_block, daemon=True).start()
    if not first.wait(FIRST_BLOCK_TIMEOUT) or process.poll() is not None:
        process.kill()
        process.wait()
        reader.join()
        sys.exit(f"{config}: no block before the signal (exit {process.returncode}):\n{stderr}")
    os.kill(process.pid, signal_number)
    try:
        code = process.wait(EXIT_TIMEOUT)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        sys.exit(f"{config}: still running {EXIT_TIMEOUT} s after the signal")
    reader.join()
    return code, "".join(stderr)


def require(condition, message):
    """Exit with message unless condition holds."""
    if not condition:
        sys.exit(message)


def main(sdk, root, work):
    """Run both interrupt cases; return the exit status."""
    sdk, root, work = Path(sdk), Path(root), Path(work)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)

    pd = work / "pd"
    code, stderr = interrupt(
        sdk,
        root,
        PD,
        [
            f"execution.blocks={pd_blocks()}",
            "execution.outputs=[pd_receive.signal]",
            f"stages.pd_output.params.output_dir={pd / 'raw'}",
            f"stages.detections.params.output_dir={pd / 'detections'}",
        ],
        signal.SIGINT,
    )
    require(code == 130, f"pd: exit {code}, expected 130:\n{stderr}")
    require(
        PREFIX in stderr and "CPI ended after" in stderr,
        f"pd: range-Doppler's refusal is not logged after the interrupt:\n{stderr}",
    )
    for writer in ("raw", "detections"):
        directory = pd / writer
        require(
            not (directory / "manifest.json").exists(),
            f"pd: the {writer} writer published manifest.json after the interrupt",
        )
        partial = directory / "manifest.partial"
        require(
            partial.is_file() and '"complete":false' in partial.read_text(),
            f"pd: {partial} is missing or not incomplete",
        )
    print("pd: SIGINT exits 130 and both writers stay incomplete", flush=True)

    sar = work / "sar"
    code, stderr = interrupt(
        sdk,
        root,
        SAR,
        [f"stages.write.params.output_dir={sar / 'raw'}"],
        signal.SIGTERM,
    )
    require(code == 130, f"sar: exit {code}, expected 130:\n{stderr}")
    require(
        PREFIX in stderr,
        f"sar: the block writer's close error is not logged after the interrupt:\n{stderr}",
    )
    partial = sar / "raw" / "manifest.partial"
    require(partial.is_file(), f"sar: {partial} was not written")
    require('"complete":false' in partial.read_text(), f"sar: {partial} is not incomplete")
    print("sar: SIGTERM exits 130 and leaves manifest.partial", flush=True)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
