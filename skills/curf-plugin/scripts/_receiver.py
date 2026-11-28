# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The checks of a receiver-effect plug-in project (track receiver-sample); used by check.py."""

import json
import os
import subprocess
import time

import _common as common
import _project as project_files
import numpy as np

# The base pipeline as the receiver check runs it.
SAMPLES = 1024  # per pulse; the echo of the base target ends before sample ECHO_FREE_FROM
ECHO_FREE_FROM = 128


def read_samples(path, count, what):
    """A sample file as a flat complex64 array of `count` finite samples."""
    if not path.is_file():
        raise common.StepError(f"{path} does not exist")
    samples = np.fromfile(path, dtype="<c8")
    if samples.size != count:
        raise common.StepError(f"{what} {path} holds {samples.size} samples, expected {count}")
    if not np.all(np.isfinite(samples.view(np.float32))):
        raise common.StepError(f"{what} {path} holds a value that is not finite")
    return samples


def hints(reference, port, source):
    """Likely causes of a mismatch, from the pattern of the differences."""
    found = []
    close = lambda a, b: np.allclose(a, b, rtol=1e-4, atol=1e-6 * np.max(np.abs(b)))  # noqa: E731
    if close(port, np.conj(reference)):
        found.append("the output is the complex conjugate of the original's: the sign of Q.")
    if close(port, reference.imag + 1j * reference.real):
        found.append("I and Q are swapped.")
    if close(port, source):
        found.append(
            "the port returns its input unchanged: the effect is not applied, or the "
            "case values leave it inactive in the port only (a unit or scale)."
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        mask = np.abs(reference) > 1e-3 * np.max(np.abs(reference))
        ratio = np.abs(port[mask]) / np.abs(reference[mask])
    if ratio.size and np.ptp(ratio) < 1e-4 * np.max(ratio) and abs(ratio.flat[0] - 1) > 1e-4:
        found.append(
            f"every |sample| is {float(ratio.flat[0]):.6g} times the original's: a "
            "constant factor (dB against linear, power against voltage gain)."
        )
    small = np.abs(source) < 1e-2 * np.max(np.abs(source))
    if small.any() and close(port[small], reference[small]) and not close(port, reference):
        found.append(
            "small samples match and large ones do not: a threshold, clip level or "
            "full-scale value (its unit, or peak against RMS)."
        )
    return found


def compare(reference, port, source, tolerance, what):
    """Largest sample difference over the reference's peak; raises when above `tolerance`."""
    peak = float(np.max(np.abs(reference)))
    difference = float(np.max(np.abs(port - reference)))
    measured = difference / peak if peak > 0 else difference
    if measured > tolerance:
        index = int(np.argmax(np.abs(port - reference)))
        lines = [
            f"  sample_relative: measured {measured:.3e}, allowed {tolerance:.3e}",
            f"  worst sample (flat index {index}): input {source[index]}",
            f"    original {reference[index]}",
            f"    {what:<8} {port[index]}",
        ]
        causes = hints(reference, port, source)
        if causes:
            lines.append("  likely cause:")
            lines += [f"    - {cause}" for cause in causes]
        raise common.StepError(f"the {what} does not match the original code:\n" + "\n".join(lines))
    return measured


class ReceiverCheck:
    """One check run on a receiver-effect project."""

    def __init__(self, project, sdk):
        self.project = project
        self.root = project["root"]
        self.sdk = sdk
        self.out = self.root / "build/check"
        self.out.mkdir(parents=True, exist_ok=True)
        self.case_file = self.root / "check/case.yaml"
        self.case = common.read_case(self.case_file)
        self.tolerances = common.load_yaml(self.root / "check/tolerances.yaml")
        self.signal = common.load_yaml(self.root / "check/signal.yaml")
        self.fixture, self.layout = common.receiver_fixture()
        self.reference = None

    def step_project(self):
        """No locked file was edited, and the build is newer than every source."""
        return project_files.project_step(self.project)

    def step_reference(self):
        """The reference file is present, of the fixture's size and current."""
        source = self.root / "check/input.c64"
        if (
            not source.is_file()
            or source.read_bytes() != self.fixture.astype("<c8").tobytes()
            or (self.root / "check/input.txt").read_text() != common.layout_text(self.layout)
        ):
            raise common.StepError(
                "check/input.c64 or check/input.txt was changed. They are the "
                "fixed test samples and must stay as new_project.py wrote "
                "them."
            )
        reference = self.root / "check/reference.c64"
        if not reference.is_file():
            raise common.StepError(
                "check/reference.c64 does not exist. Produce it by running the ORIGINAL code "
                "on check/input.c64 with the values of check/case.yaml (original/harness.py)."
            )
        if reference.stat().st_mtime < self.case_file.stat().st_mtime:
            raise common.StepError(
                "check/case.yaml is newer than check/reference.c64: run the "
                "harness again so the reference matches the case."
            )
        self.reference = read_samples(reference, self.fixture.size, "the reference")
        return {"samples": int(self.fixture.size)}

    def step_model(self):
        """The effect alone reproduces the reference on the fixed samples."""
        if self.reference is None:
            self.step_reference()
        dump = self.root / "build/model_dump/model_dump"
        if not dump.is_file():
            raise common.StepError(f"{dump} does not exist; run build.py first")
        port_file = self.out / "port.c64"
        common.run_logged(
            [
                str(dump),
                str(self.case_file),
                str(self.root / "check/input.c64"),
                str(self.root / "check/input.txt"),
                str(port_file),
            ],
            self.out / "model_dump.log",
        )
        port = read_samples(port_file, self.fixture.size, "the port's output")
        source = self.fixture.ravel()
        if np.array_equal(self.reference, source):
            raise common.StepError(
                "the original code returns the fixed samples unchanged, so the check proves "
                "nothing. The samples span 1e-8 to 1e3 sqrt(W): choose case values at which "
                "the effect acts, or the harness does not apply the effect."
            )
        measured = compare(
            self.reference, port, source, float(self.tolerances["sample_relative"]), "port"
        )
        return {"sample_relative": measured}

    def step_describe(self):
        """curf-run lists the type as a receiver effect with every parameter of the case."""
        plugin = common.installed_plugin(self.project)
        command = [
            str(self.sdk / "bin/curf-run"),
            "--describe",
            self.project["type_name"],
            "--plugin",
            str(plugin),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        (self.out / "describe.json").write_text(result.stdout)
        if result.returncode != 0:
            raise common.StepError(
                f"curf-run --describe failed (exit {result.returncode}):\n"
                f"{result.stderr.strip()}\nIf the message names the SDK build or "
                "configuration, the SDK was rebuilt after the plug-in: run build.py again."
            )
        description = json.loads(result.stdout)
        if (
            description.get("kind") != "model"
            or description.get("interface", {}).get("id") != "IReceiverEffect"
        ):
            raise common.StepError(
                f"{self.project['type_name']} is not registered as an IReceiverEffect model"
            )
        declared = set(description["params"].get("properties", {}))
        missing = sorted(set(self.case) - declared)
        if missing:
            raise common.StepError(
                "check/case.yaml names parameters the plug-in does not "
                "declare: " + ", ".join(missing)
            )
        return {
            "parameters": sorted(declared),
            "left_at_default_in_case": sorted(declared - set(self.case)),
        }

    def _pipeline(self, directory, power_w, noise_rms, with_effect):
        """Write one variant of the base pipeline; returns its path."""
        document = common.load_yaml(common.BASE_PIPELINE)
        models = document["models"]
        models["timing"]["params"]["sample_count"] = SAMPLES
        models["timing"]["params"]["peak_power_w"] = float(power_w)
        models["noise"]["params"]["noise"] = (
            {"mode": "rms", "complex_rms_sqrt_w": float(noise_rms)}
            if noise_rms > 0
            else {"mode": "off"}
        )
        if with_effect:
            models["effect"] = {"type": self.project["type_name"], "params": dict(self.case)}
            document["stages"]["receive"]["models"]["effects"] = ["noise", "effect"]
        document["stages"]["output"]["params"]["output_dir"] = str(directory / "out")
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "pipeline.yaml"
        common.dump_yaml(document, path)
        return path

    def _run(self, directory, power_w, noise_rms, with_effect):
        """Run one variant; returns (samples, frame record, sample file)."""
        pipeline = self._pipeline(directory, power_w, noise_rms, with_effect)
        plugins = common.shipped_plugins(self.sdk)
        if with_effect:
            plugins = [*plugins, common.installed_plugin(self.project)]
        common.run_pipeline(self.sdk, pipeline, directory, plugins)
        files = sorted((directory / "out").rglob("block-0.c64"))
        frames = sorted((directory / "out").rglob("frames.jsonl"))
        if len(files) != 1 or len(frames) != 1:
            raise common.StepError(f"the run wrote no raw IQ beneath {directory / 'out'}")
        record = json.loads(frames[0].read_text().splitlines()[0])
        return np.fromfile(files[0], dtype="<c8"), record, files[0]

    def step_iq(self):
        """The plug-in in the base pipeline gives what the original gives on the same signal."""
        peak = float(self.signal["peak_sqrt_w"])
        noise_rms = float(self.signal["noise_rms_sqrt_w"])
        if not peak > 0 or noise_rms < 0:
            raise common.StepError(
                "check/signal.yaml: peak_sqrt_w must be positive and "
                "noise_rms_sqrt_w zero or positive"
            )
        runs = self.out / "runs" / f"{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}"

        # The transmit power that gives the requested echo peak.
        calibration, _, _ = self._run(runs / "calibration", 1.0, 0.0, False)
        unit_peak = float(np.max(np.abs(calibration)))
        if not unit_peak > 0:
            raise common.StepError("the base pipeline produced no echo")
        power_w = (peak / unit_peak) ** 2

        before, record, before_file = self._run(runs / "without", power_w, noise_rms, False)
        try:
            after, after_record, _ = self._run(runs / "with", power_w, noise_rms, True)
        except common.StepError as failure:
            raise common.StepError(
                f"the plug-in did not run in the base pipeline.\n{failure}"
            ) from None
        if after.size != before.size:
            raise common.StepError("the plug-in changed the number of samples")
        result = {"run_directory": str(runs), "input_peak_sqrt_w": float(np.max(np.abs(before)))}
        if np.array_equal(after, before):
            raise common.StepError(
                "the plug-in left the pipeline's signal unchanged, so the check proves "
                f"nothing. The echo peaks at {peak:g} sqrt(W) with {noise_rms:g} sqrt(W) RMS "
                "noise (check/signal.yaml): choose levels or case values at which the effect "
                "acts. If the effect alone changed the fixed samples (the model step "
                "passed), the cause is on the GPU: run build.py again and read its output."
            )

        # The original code on the samples the effect received.
        shape = record["shape"]
        header = record["signal_header"]
        layout = {
            "n_ch": shape[0],
            "n_pulse": shape[1],
            "n_samp": shape[2],
            "first_pulse": record["block_header"]["window_begin"],
            "axis0_s": header["axis0"],
            "sample_rate_hz": 1.0 / header["axis_step"],
        }
        layout_file = runs / "without/input.txt"
        layout_file.write_text(common.layout_text(layout))
        expected_file = runs / "expected.c64"
        command = [
            *common.harness_command(self.root),
            str(before_file),
            str(layout_file),
            str(expected_file),
        ]
        try:
            common.run_logged(command, runs / "harness.log", cwd=self.root)
        except common.StepError as failure:
            raise common.StepError(
                f"the harness (check/harness.txt) failed on the pipeline's samples.\n{failure}"
            ) from None
        expected = read_samples(expected_file, before.size, "the harness output")
        try:
            result["sample_relative"] = compare(
                expected, after, before, float(self.tolerances["sample_relative"]), "plug-in"
            )
        except common.StepError as failure:
            raise common.StepError(
                f"{failure}\nThe effect alone matched the original on the fixed samples, so the "
                "difference is between the model and the pipeline: a parameter that reaches "
                "the plug-in with another value or unit than in check/case.yaml, or an effect "
                f"that depends on more than its arguments.\n  runs: {runs}"
            ) from None

        # Reported against measured noise power, in the echo-free samples.
        reported = float(after_record["signal_description"]["noise_power"])
        result["reported_noise_power_w"] = reported
        if noise_rms > 0:
            tail = after.reshape(shape)[:, :, ECHO_FREE_FROM:]
            measured = float(np.mean(np.abs(tail - tail.mean()) ** 2))
            result["measured_noise_power_w"] = measured
            scale = max(reported, measured)
            relative = abs(reported - measured) / scale if scale > 0 else 0.0
            result["noise_power_relative"] = relative
            allowed = float(self.tolerances["noise_power_relative"])
            if relative > allowed:
                raise common.StepError(
                    f"the plug-in reports an output noise power of {reported:.4e} W, but the "
                    f"echo-free part of its output has {measured:.4e} W (relative difference "
                    f"{relative:.3f}, allowed {allowed:.3f}). describe_output() in "
                    "src/model.cpp must return the noise power after the effect; ask the user "
                    "for the formula if the original code does not give it."
                )
            result["noise_check"] = "passed"
        else:
            result["noise_check"] = "not applicable: no input noise (noise_rms_sqrt_w is 0)"
        result["iq_comparison"] = "passed"
        return result
