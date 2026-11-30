# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run one track of the curf-plugin skill on its unmodified template.

The scripts are those installed with the SDK (<sdk>/share/curf/skills), so
the install rule is covered too. Steps: preflight, new_project, build, the
placeholder original's harness, check (all four steps must pass, with the
pipeline comparison made), insert into the PD example pipeline. Then, each
followed by a restore:
- a file that must not be edited is changed: the build must refuse, and
  new_project.py --repair must put it back;
- a source is changed without a rebuild: the check must refuse the stale build;
- scatterer tracks: a value of the case is written into the model, which still
  matches check/case.yaml: the hidden second case must fail;
- receiver track: the effect calls a host-only function: the build must refuse;
- the port is made wrong: the check must fail at the model step and name the
  cause.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

# Per track: the type name, the file and text of the port to break, its
# replacement, and the cause check.py must name.
TRACKS = {
    "scatterer-host": (
        "ctest.scattering.line",
        "src/model.cpp",
        "scatterer.amplitude[1] = ",
        "scatterer.amplitude[1] = -",
        "complex conjugates",
    ),
    "scatterer-kernel": (
        "ctest.scattering.line",
        "src/model.cu",
        "scatterer.amplitude[1] = ",
        "scatterer.amplitude[1] = -",
        "complex conjugates",
    ),
    "receiver-sample": (
        "ctest.receiver.railclip",
        "src/effect.hpp",
        "return {i, q};",
        "return {i, -q};",
        "complex conjugate",
    ),
}


def run(command, expect=0):
    """Run a command; fail the test unless it exits `expect`. Returns its output."""
    result = subprocess.run([str(part) for part in command], capture_output=True, text=True)
    output = result.stdout + result.stderr
    if result.returncode != expect:
        sys.exit(
            f"exit {result.returncode}, expected {expect}: {' '.join(map(str, command))}\n{output}"
        )
    return output


def main():
    """Run the track and exit non-zero on the first step that goes wrong."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", required=True, choices=sorted(TRACKS))
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--repository", type=Path, required=True)
    args = parser.parse_args()
    type_name, port_file, good, bad, cause = TRACKS[args.track]

    scripts = args.sdk / "share/curf/skills/curf-plugin/scripts"
    if not scripts.is_dir():
        sys.exit(f"the SDK does not install the skill: {scripts}")
    python = sys.executable
    shutil.rmtree(args.work, ignore_errors=True)
    args.work.mkdir(parents=True)
    project = args.work / "project"

    # No --sdk: the scripts find the SDK they are installed in.
    run([python, scripts / "preflight.py", "--dest", project])
    run(
        [
            python,
            scripts / "new_project.py",
            "--track",
            args.track,
            "--type-name",
            type_name,
            "--dest",
            project,
        ]
    )
    run([python, scripts / "build.py", "--project", project])
    run([python, project / "original/harness.py"])
    output = run([python, scripts / "check.py", "--project", project])
    assert output.splitlines()[-1] == "CHECK PASSED", output
    result = json.loads((project / "build/check/result.json").read_text())
    steps = result["steps"]
    names = ("project", "reference", "model", "describe", "iq")
    assert [steps[name]["status"] for name in names] == ["passed"] * 5, steps
    assert steps["iq"]["iq_comparison"] == "passed", steps["iq"]
    if args.track.startswith("receiver"):
        assert steps["iq"]["noise_check"] == "passed", steps["iq"]
        assert steps["iq"]["sample_relative"] <= result["tolerances"]["sample_relative"]
    else:
        assert steps["iq"]["iq_relative"] <= result["tolerances"]["iq_relative"], steps["iq"]
        assert steps["iq"]["plugin_peak_sqrt_w"] > 0, steps["iq"]

    example = (
        args.repository / "examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml"
    )
    output = run(
        [
            python,
            scripts / "insert.py",
            "--project",
            project,
            "--input",
            example,
            "--out",
            args.work / "pd-with-plugin.yaml",
        ]
    )
    assert "validated" in output, output

    # The ready C++ harness gives a reference the same project passes with.
    harness_file = project / "check/harness.txt"
    python_harness = harness_file.read_text()
    harness_file.write_text("bash original/cpp_harness/run.sh\n")
    output = subprocess.run(
        ["bash", "original/cpp_harness/run.sh"], cwd=project, capture_output=True, text=True
    )
    assert output.returncode == 0 and "wrote check/reference" in output.stdout, (
        output.stdout + output.stderr
    )
    output = run([python, scripts / "check.py", "--project", project])
    assert output.splitlines()[-1] == "CHECK PASSED", output
    harness_file.write_text(python_harness)
    run([python, project / "original/harness.py"])

    port = project / port_file
    good_text = port.read_text()

    def rebuild_and_check(expect):
        run([python, scripts / "build.py", "--project", project])
        return run(
            [python, scripts / "check.py", "--project", project, "--reset-attempts"], expect=expect
        )

    # A file that must not be edited: refused by the build, restored by --repair.
    locked = project / "src/plugin.cpp"
    locked.write_text(locked.read_text() + "// edited\n")
    output = run([python, scripts / "build.py", "--project", project], expect=1)
    assert "must not be edited" in output and "src/plugin.cpp" in output, output
    output = run([python, scripts / "new_project.py", "--repair", project])
    assert "src/plugin.cpp" in output, output
    run([python, scripts / "build.py", "--project", project])

    # A source changed after the build: the check refuses the stale plug-in.
    port.write_text(good_text + "\n")
    output = run([python, scripts / "check.py", "--project", project], expect=1)
    assert "[project] FAILED" in output and "changed after the last build" in output, output
    port.write_text(good_text)

    # A case value written into the model matches check/case.yaml but not the second case.
    if args.track.startswith("scatterer"):
        fixed = "arguments.spacing_m = 9.0;" if args.track.endswith("kernel") else None
        if fixed:
            wanted = "arguments.spacing_m = parameters.spacing_m;"
            assert good_text.count(wanted) == 1, port
            port.write_text(good_text.replace(wanted, fixed))
        else:
            assert good_text.count("parameters.spacing_m") == 1, port
            port.write_text(good_text.replace("parameters.spacing_m", "9.0"))
        output = rebuild_and_check(expect=1)
        assert "[model] FAILED" in output and "second case" in output, output
        port.write_text(good_text)

    # GPU code that calls a host-only function builds with a warning and then does
    # nothing at run time; the build must refuse it and say what to use instead.
    if args.track.startswith("receiver"):
        assert good_text.count("return {i, q};") == 1 and "#include <cmath>" in good_text, port
        port.write_text(
            good_text.replace("#include <cmath>", "#include <algorithm>\n#include <cmath>").replace(
                "return {i, q};", "return {std::max(i, -1.0e30f), q};"
            )
        )
        output = run([python, scripts / "build.py", "--project", project], expect=1)
        assert "exists only on the host" in output and "src/effect.hpp" in output, output
        port.write_text(good_text)

    # A wrong port must be caught, with its cause named.
    assert good_text.count(good) == 1, port
    port.write_text(good_text.replace(good, bad))
    output = rebuild_and_check(expect=1)
    assert "[model] FAILED" in output and cause in output, output

    # And the restored project passes again.
    port.write_text(good_text)
    output = rebuild_and_check(expect=0)
    assert output.splitlines()[-1] == "CHECK PASSED", output
    print(f"skills.curf_plugin {args.track} passed")


if __name__ == "__main__":
    main()
