# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the installed CLI against the public grammar and JSON contract.

Reference values and gates are fixed in this file. Candidate output never updates it.
"""

import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

AREAS = {
    "schema",
    "repeatability",
    "chunk_invariance",
    "domain",
    "block_overlap",
    "streams",
    "resources",
    "ownership",
    "concurrency",
    "abi",
    "single_source",
    "time_identity",
    "phase_spectra",
    "hooks",
    "external_rf",
    "power",
    "polarization",
}
ROW_FIELDS = {
    "type",
    "case",
    "variant",
    "block_index",
    "semantic_id",
    "area",
    "check",
    "state",
    "applicable",
    "status_code",
    "measured",
    "expected",
    "rule",
    "reason",
    "reference_provenance",
}


def require(condition, message):
    """Require the fixed acceptance condition."""
    if not condition:
        raise AssertionError(message)


def call(cli, arguments, code):
    """Run one CLI request and check its required exit code."""
    result = subprocess.run(
        [str(cli), *map(str, arguments)], capture_output=True, text=True, check=False, timeout=60
    )
    require(
        result.returncode == code,
        f"exit {result.returncode}, expected {code}: {arguments}\n{result.stderr}",
    )
    return result


def digest(path):
    """Hash a plug-in for provenance."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def report(text, complete, selected_type=None, selected_case=None):
    """Check report fields, totals and the completion rule."""
    data = json.loads(text)
    require(data["schema_version"] == 1, "JSON schema version")
    require(data["scope"] == "runtime-infrastructure", "JSON scope")
    scope = str(data["allocator_scope"])
    require("IAllocator" in scope, "allocator scope does not identify IAllocator")
    require("hidden" in scope.lower(), "allocator scope omits hidden allocation limit")
    require(isinstance(data["candidate_types"], list), "candidate type list")
    require(isinstance(data["provider_types"], list), "provider type list")
    require(data["complete"] is complete, "JSON complete")
    rows = data["rows"]
    require(isinstance(rows, list) and rows, "JSON rows")
    totals = {"passed": 0, "failed": 0, "pending": 0, "required_pending": 0}
    covered = set()
    for row in rows:
        require(row.keys() >= ROW_FIELDS, f"missing row fields: {ROW_FIELDS - row.keys()}")
        require(row["state"] in {"passed", "failed", "pending"}, "unknown evidence state")
        require(isinstance(row["applicable"], bool), "applicability is not bool")
        require(isinstance(row["rule"], str) and row["rule"], "missing copied rule")
        totals[row["state"]] += 1
        if row["state"] == "pending" and row["applicable"]:
            totals["required_pending"] += 1
        if not row["applicable"]:
            require(row["state"] != "passed", "inapplicable evidence counted as passed")
            require(isinstance(row["reason"], str) and row["reason"], "inapplicable reason")
        for name in ("measured", "expected"):
            value = row[name]
            require(
                isinstance(value, (int, float)) or value in {"+inf", "-inf", "nan"},
                "measurement encoding",
            )
        if selected_type is not None:
            require(row["type"] == selected_type, "type selector leaked rows")
        if selected_case is not None:
            registration = (
                selected_type is not None
                and row["type"] == selected_type
                and row["case"] == "registration"
                and row["area"] == "schema"
                and row["variant"] == "registration"
                and row["block_index"] == -1
                and row["semantic_id"] == -1
                and row["check"].startswith("schema.")
            )
            require(row["case"] == selected_case or registration, "case selector leaked rows")
        covered.add(row["area"].replace("-", "_"))
    if selected_type is not None and selected_case is not None:
        require(covered == AREAS, "selected case does not preserve all 17 areas")
    for key, value in totals.items():
        require(data["totals"][key] == value, f"JSON total {key}")
    require(
        complete == (totals["failed"] == 0 and totals["required_pending"] == 0), "completion rule"
    )
    return data


def readiness_groups(data, case_name, omitted):
    """Check each real delayed call and its close under the same variant."""
    rows = [
        row
        for row in data["rows"]
        if row["type"] == "acceptance.omit_ready" and row["case"] == case_name
    ]
    if not omitted:
        require(not any(row["state"] == "failed" for row in rows), "waited control Failed row")

    def passed(row, area, check):
        return (
            row["area"] == area
            and row["check"] == check
            and row["state"] == "passed"
            and row["status_code"] == "ok"
        )

    require(
        any(passed(row, "repeatability", "repeatability.paired_runs") for row in rows),
        "readiness paired repeats",
    )
    require(
        any(
            passed(row, "chunk_invariance", "chunk_invariance.independent_reference")
            for row in rows
        ),
        "readiness independent chunk references",
    )
    require(
        any(
            row["area"] == "concurrency"
            and row["check"] == "concurrency"
            and row["applicable"]
            and row["state"] == "pending"
            and row["status_code"] == "not_supported"
            for row in rows
        ),
        "readiness concurrency must remain required Pending",
    )
    expected_state = "failed" if omitted else "passed"
    expected_status = "invalid_argument" if omitted else "ok"
    for variant, block, semantic in (
        ("whole", 19, 71),
        ("repeat", 19, 71),
        ("new-block-same-semantic", 20, 71),
        ("left-partition", 21, 71),
        ("right-partition", 22, 73),
        ("minimum-workspace", 23, 71),
    ):
        selected = [
            row
            for row in rows
            if row["variant"] == variant
            and row["block_index"] == block
            and row["semantic_id"] == semantic
        ]
        for area, check in (
            ("phase_spectra", "arithmetic.independent_reference"),
            ("streams", "streams.direct_graph_capture"),
            ("repeatability", "repeatability.same_seed"),
            ("resources", "resources.setup_allocations"),
            ("resources", "resources.steady_state_allocations"),
        ):
            require(
                any(passed(row, area, check) for row in selected),
                f"{case_name}/{variant}: missing Passed {check}",
            )
        require(
            any(
                row["area"] == "ownership"
                and row["check"] == "ownership.retained_output"
                and row["applicable"]
                and row["state"] == "pending"
                and row["status_code"] == "not_supported"
                for row in selected
            ),
            f"{case_name}/{variant}: retained model output must remain required Pending",
        )
        execution = readiness = arithmetic = False
        delayed_groups = completed_groups = 0
        for row in selected:
            if row["area"] == "resources" and row["check"] == "resources.prepare_status":
                execution = readiness = arithmetic = False
            if row["area"] == "streams" and row["check"] == "execution.status":
                execution = passed(row, "streams", "execution.status")
            if row["area"] == "streams" and row["check"] == "streams.input_readiness":
                delayed_groups += 1
                readiness = row["state"] == expected_state and row["status_code"] == expected_status
            if row["area"] == "streams" and row["check"] == "streams.delayed_arithmetic":
                arithmetic = (
                    row["state"] == expected_state and row["status_code"] == expected_status
                )
            if (
                passed(row, "ownership", "ownership.finish_and_shutdown")
                and execution
                and readiness
                and arithmetic
            ):
                completed_groups += 1
        require(
            delayed_groups == 1 and completed_groups == 1,
            f"{case_name}/{variant}: expected one complete delayed "
            "execution/readiness/arithmetic/close group",
        )


def main():
    """Check the installed CLI with independent fixed fixtures."""
    require(len(sys.argv) == 9, "Expected CLI, six pack paths, and new report directory")
    cli, candidate, faults, provider, major, size, pointer, output = map(Path, sys.argv[1:])
    output = output / f"run-{time.time_ns()}"
    output.mkdir(parents=True, exist_ok=False)
    # Hashes are computed for provenance, never for expected numerical output.
    base = [
        "--plugin",
        candidate,
        "--sha256",
        digest(candidate),
        "--provider",
        provider,
        "--sha256",
        digest(provider),
    ]
    select = ["--type", "acceptance.affine", "--case", "affine"]
    good = call(cli, [*base, *select], 0)
    data = report(good.stdout, True, "acceptance.affine", "affine")
    candidates = {item["name"]: item for item in data["candidate_types"]}
    providers = {item["name"]: item for item in data["provider_types"]}
    require(
        set(candidates) == {"acceptance.affine", "acceptance.literal_gain"},
        "candidate registry type names",
    )
    require(set(providers) == {"acceptance.independent_provider"}, "provider registry type names")
    require(
        candidates["acceptance.affine"]["kind"] == "stage"
        and candidates["acceptance.affine"]["selected"] is True,
        "stage selection metadata",
    )
    require(
        candidates["acceptance.literal_gain"]["kind"] == "model"
        and candidates["acceptance.literal_gain"]["selected"] is False,
        "model selection metadata",
    )
    require(
        providers["acceptance.independent_provider"]["kind"] == "model", "provider kind metadata"
    )
    plugin_data = json.dumps(data["plugins"])
    for path in (candidate, provider):
        require(
            str(path) in plugin_data and digest(path) in plugin_data, "plugin path/hash provenance"
        )
    roles = {item["role"]: item for item in data["plugins"]}
    require(set(roles) == {"subject", "provider"}, "plugin provenance roles")
    require(
        roles["subject"]["path"] == str(candidate) and roles["provider"]["path"] == str(provider),
        "plugin role paths",
    )
    require(all(item["name"] for item in roles.values()), "plugin provenance names")
    require(
        any(
            row["reference_provenance"]
            and "independent-public-contract-v1" in row["reference_provenance"]
            for row in data["rows"]
        ),
        "independent reference provenance",
    )
    require(
        any(
            row["variant"] and row["block_index"] >= 19 and row["semantic_id"] >= 71
            for row in data["rows"]
        ),
        "variant and semantic identity",
    )
    saved = output / "good.json"
    written = call(cli, [*base, *select, "--report", saved], 0)
    require(written.stdout == "", "file report also emitted JSON on stdout")
    report(saved.read_text(), True, "acceptance.affine", "affine")
    report(
        call(cli, [*base, *select, "--report", "-"], 0).stdout,
        True,
        "acceptance.affine",
        "affine",
    )
    model = report(
        call(
            cli, [*base, "--type", "acceptance.literal_gain", "--case", "literal-model"], 0
        ).stdout,
        True,
        "acceptance.literal_gain",
        "literal-model",
    )
    require(any(row["measured"] == "+inf" for row in model["rows"]), "raw SER +inf encoding")

    bad_base = [*base, "--plugin", faults]
    for name, area in (
        ("acceptance.allocate_during_execute", "resources"),
        ("acceptance.omit_ownership", "ownership"),
        ("acceptance.wrong_metadata", "abi"),
        ("acceptance.wrong_factory_type", "abi"),
        ("acceptance.wrong_arithmetic", "repeatability"),
    ):
        failure = report(
            call(cli, [*bad_base, "--type", name, "--case", "affine"], 1).stdout,
            False,
            name,
            "affine",
        )
        require(
            any(row["area"] == area and row["state"] == "failed" for row in failure["rows"]),
            f"named {area} fault was not rejected",
        )
    readiness_name = "acceptance.omit_ready"
    readiness_failure = report(
        call(cli, [*bad_base, "--type", readiness_name, "--case", "affine"], 1).stdout,
        False,
        readiness_name,
        "affine",
    )
    require(readiness_failure["totals"]["failed"] > 0, "readiness fault lacks actual Failed rows")
    readiness_groups(readiness_failure, "affine", True)
    waited = report(
        call(cli, [*bad_base, "--type", readiness_name, "--case", "waited_control"], 1).stdout,
        False,
        readiness_name,
        "waited_control",
    )
    require(
        waited["totals"]["failed"] == 0 and waited["totals"]["required_pending"] > 0,
        "waited control must have zero Failed rows and retain required Pending duties",
    )
    readiness_groups(waited, "waited_control", False)
    for arguments in (
        ["--plugin", candidate, *select],
        [*base, "--type", "acceptance.absent_type"],
        [*base, "--type", "acceptance.affine", "--case", "absent-case"],
        [*base, "--type", "acceptance.affine", "--case", "expected-work-limit"],
    ):
        missing = report(call(cli, arguments, 1).stdout, False)
        require(
            missing["totals"]["required_pending"] > 0, "missing evidence is not required pending"
        )
    listing = call(cli, [*base, "--list-types"], 0)
    require(
        "acceptance.affine" in listing.stdout and "acceptance.literal_gain" in listing.stdout,
        "type listing",
    )
    checks = call(cli, ["--list-checks"], 0).stdout.replace("-", "_")
    words = set(re.findall(r"[a-z_]+", checks))
    require(words >= AREAS, "check listing lost plan areas")
    require("--provider" in call(cli, ["--help"], 0).stdout, "help grammar")
    call(cli, ["--list-checks", "--timeout-ms", "1", "--device", "0"], 0)
    call(cli, ["--list-checks", "--timeout-ms", "60000"], 0)
    for invalid in (
        ["--unknown"],
        ["positional"],
        ["--plugin"],
        ["--provider", "relative.so"],
        ["--plugin", "relative.so"],
        ["--type", "a", "--type", "b"],
        ["--case", "a", "--case", "b"],
        ["--list-types", "--list-checks"],
        ["--timeout-ms", "1", "--timeout-ms", "2"],
        ["--device", "0", "--device", "0"],
        ["--report", "-", "--report", "-"],
        ["--timeout-ms", "0"],
        ["--timeout-ms", "60001"],
        ["--timeout-ms", "1x"],
        ["--device", "1"],
        ["--device", "-1"],
        ["--sha256", "0" * 64],
        ["--plugin", candidate, "--sha256", "x" * 64],
        ["--plugin", candidate, "--sha256", "0" * 63],
        ["--plugin", candidate, "--sha256", digest(candidate), "--sha256", digest(candidate)],
        [*base, *select, "--report", output / "missing-parent" / "report.json"],
        ["--plugin", output / "absent.so"],
        ["--plugin", candidate, "--sha256", "0" * 64],
        ["--plugin", candidate, "--provider", provider, "--sha256", digest(candidate)],
    ):
        call(cli, invalid, 2)
    for malformed in (major, size, pointer):
        call(cli, ["--plugin", candidate, "--provider", malformed, *select], 2)
    (output / "cli-summary.json").write_text(
        json.dumps(
            {
                "result": "passed",
                "reference": "independent-public-contract-v1",
                "candidate_sha256": digest(candidate),
                "provider_sha256": digest(provider),
            },
            indent=2,
        )
        + "\n"
    )
    print("Independent installed CLI acceptance passed")


if __name__ == "__main__":
    main()
