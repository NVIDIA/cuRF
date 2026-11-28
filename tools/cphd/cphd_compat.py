# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Manual, read-only by default CPHD compatibility qualification (not scientific certification)."""

import argparse
import copy
import json
import pathlib
import sys
from importlib.metadata import version as package_version

import lxml.etree as etree
import numpy as np
import sarkit.cphd as cphd
from cphd_native import Native, NativeError
from sarkit.verification import CphdConsistency


class LimitError(RuntimeError):
    """Qualification limits exceeded; no claim about malformed scientific input."""


def require(condition, message):
    """Reject a qualification condition with its associated diagnostic."""
    if not condition:
        raise ValueError(message)


def inspect(path, budget):
    """Bound untrusted header/XML allocations before constructing the independent reader."""
    with path.open("rb") as stream:
        header = stream.read(65536)
        end = header.find(b"\f\n")
        require(end >= 0, "Missing header terminator within 64 KiB")
        lines = header[:end].splitlines()
        require(lines and lines[0].startswith(b"CPHD/"), "Not a CPHD file")
        values = {}
        for line in lines[1:]:
            key, value = line.split(b":=", 1)
            key = key.strip().decode()
            require(key not in values, "Duplicate header key")
            values[key] = value.strip().decode()
        offset, size = (int(values[key]) for key in ("XML_BLOCK_BYTE_OFFSET", "XML_BLOCK_SIZE"))
        require(offset >= end + 2 and size > 0, "Invalid XML block interval")
        require(offset + size + 2 <= path.stat().st_size, "Truncated XML block")
        if size > budget:
            raise LimitError("XML exceeds --max-bytes")
        stream.seek(offset)
        xml = stream.read(size)
        require(stream.read(2) == b"\f\n", "Missing XML terminator")
        require(b"<!DOCTYPE" not in xml, "DTD is outside the qualification profile")
        root = etree.fromstring(xml, etree.XMLParser(resolve_entities=False, no_network=True))
    return root, values


def product_version(path):
    """Read the declared CPHD version without rewriting the product."""
    with path.open("rb") as stream:
        return stream.readline(65536).decode().strip()


def schema_path(namespace):
    """Use only the installed independent tool's bundled normative schema."""
    schema = cphd.VERSION_INFO.get(namespace, {}).get("schema")
    if schema is None:
        raise LimitError("No independent schema available for this namespace")
    return schema


def validate(root, header, version):
    """Run SARkit metadata/header consistency without materializing whole-channel PVPs."""
    schema = schema_path(etree.QName(root).namespace)
    validator = etree.XMLSchema(etree.parse(str(schema)))
    valid = validator.validate(root)
    consistency = CphdConsistency(root, file_type_header=version + "\n", kvp_list=header)
    consistency.check()
    # Stable, individual failed assertions allow source and output defects to be distinguished.
    failures = sorted(
        f"{name}: {detail['details']}"
        for name, result in consistency.failures().items()
        for detail in result["details"]
        if not detail["passed"] and detail["details"] != "Exception Raised"
    )
    return {
        "schema_valid": valid,
        "schema_errors": [entry.message for entry in validator.error_log],
        "consistency_failures": failures,
        "consistency_tool_errors": sorted(
            name
            for name, result in consistency.failures().items()
            if any(detail["details"] == "Exception Raised" for detail in result["details"])
        ),
        "consistency_skips": sorted(consistency.skips()),
        "scope": "XSD and SARkit metadata/header checks; full-PVP and file-data checks skipped",
    }


def text(node, path):
    """Read the text of a required metadata element."""
    return node.findtext("/".join("{*}" + part for part in path.split("/")))


def regions(root, header):
    """List every declared payload as whole native rows, independently of cuRF."""
    data = root.find("{*}Data")
    width = {"CF8": 8, "CI4": 4, "CI2": 2}[text(data, "SignalArrayFormat")]
    stride = int(text(data, "NumBytesPVP"))
    result = []
    for index, channel in enumerate(data.findall("{*}Channel")):
        rows, samples = int(text(channel, "NumVectors")), int(text(channel, "NumSamples"))
        for kind, row_bytes, block, local in (
            ("pvp_records", stride, "PVP", "PVPArrayByteOffset"),
            ("stored_signal", samples * width, "SIGNAL", "SignalArrayByteOffset"),
        ):
            result.append(
                (
                    kind,
                    index,
                    rows,
                    row_bytes,
                    int(header[block + "_BLOCK_BYTE_OFFSET"]) + int(text(channel, local)),
                )
            )
    for index, support in enumerate(data.findall("{*}SupportArray")):
        result.append(
            (
                "support_array",
                index,
                int(text(support, "NumRows")),
                int(text(support, "NumCols")) * int(text(support, "BytesPerElement")),
                int(header["SUPPORT_BLOCK_BYTE_OFFSET"]) + int(text(support, "ArrayByteOffset")),
            )
        )
    require(
        all(rows > 0 and stride > 0 for _, _, rows, stride, _ in result), "Invalid payload shape"
    )
    return result


def field_keys(root):
    """Map independent native offsets to cuRF's documented structural field keys."""

    def visit(node, prefix=""):
        for child in node:
            if not isinstance(child.tag, str):
                continue
            name = etree.QName(child).localname
            if name == "AddedPVP":
                name += "/" + text(child, "Name").replace("%", "%25").replace("/", "%2F")
            key = prefix + name
            offset = text(child, "Offset")
            if offset is not None:
                yield int(offset) * 8, key
            else:
                yield from visit(child, key + "/")

    return dict(visit(root.find("{*}PVP")))


def compare_subset(native, path, root, payloads, count, budget):
    """Exact native-byte and native-field checks; precision-specific scaling comparisons."""
    native_bytes, fields = 0, 0
    keys = field_keys(root)
    skipped_fields = []
    selections = []
    with (
        path.open("rb") as stream,
        path.open("rb") as reference,
        cphd.Reader(reference) as reader,
    ):
        for kind, index, rows, stride, offset in payloads:
            selected = min(count, rows, budget // stride)
            if not selected:
                raise LimitError("One complete payload row exceeds --max-bytes")
            # Include both ends of each channel/array when they do not coincide.
            for first in sorted({0, rows - selected}):
                stream.seek(offset + first * stride)
                expected = stream.read(selected * stride)
                require(len(expected) == selected * stride, "Truncated source payload")
                actual = native.raw(kind, index, first, selected, len(expected))
                require(actual == expected, "Native payload mismatch")
                native_bytes += len(expected)
                selections.append(
                    {
                        "kind": kind,
                        "index": index,
                        "first": first,
                        "count": selected,
                        "bytes": len(expected),
                    }
                )
            if kind != "stored_signal":
                continue
            channel = root.findall("./{*}Data/{*}Channel")[index]
            identifier = text(channel, "Identifier")
            samples = int(text(channel, "NumSamples"))
            # Budget decoded double components, PVP record and stored bytes per vector.
            pvp_stride = int(text(root, "Data/NumBytesPVP"))
            selected = min(count, rows, budget // (samples * 16 + pvp_stride + stride))
            if not selected:
                raise LimitError("One decoded vector exceeds --max-bytes")
            for first in sorted({0, rows - selected}):
                kwargs = {"start_vector": first, "stop_vector": first + selected}
                selections.append(
                    {
                        "kind": "numerical_signal_and_pvp",
                        "index": index,
                        "first": first,
                        "count": selected,
                    }
                )
                raw = reader.read_signal(identifier, **kwargs)
                pvps = reader.read_pvps(identifier, **kwargs)
                for name, (dtype, offset) in pvps.dtype.fields.items():
                    key = keys.get(offset)
                    base, shape = dtype.subdtype or (dtype, ())
                    if key is None or base.kind not in "fiu" or base.itemsize != 8:
                        skipped_fields.append(name)
                        continue
                    actual = np.empty((selected, *shape), dtype=base.newbyteorder("="))
                    native.array(actual, index, first, selected, key)
                    np.testing.assert_array_equal(actual, pvps[name], err_msg=key)
                    fields += 1
                scales = pvps["AmpSF"] if "AmpSF" in pvps.dtype.names else np.ones(selected)
                require(np.all(np.isfinite(scales)), "Nonfinite declared AmpSF")
                for scalar, complex_type in (
                    (np.float32, np.complex64),
                    (np.float64, np.complex128),
                ):
                    actual = np.empty((selected, samples), dtype=complex_type)
                    native.array(actual, index, first, selected)
                    components = (
                        (raw["real"], raw["imag"]) if raw.dtype.fields else (raw.real, raw.imag)
                    )
                    for component, decoded in zip(
                        components, (actual.real, actual.imag), strict=False
                    ):
                        # The contract converts native samples and AmpSF to output precision
                        # before multiplication. No conjugation, FFT or domain conversion.
                        expected = component.astype(scalar) * scales.astype(scalar)[:, None]
                        np.testing.assert_array_equal(decoded, expected)
    return {
        "native_bytes": native_bytes,
        "selections": selections,
        "native_field_comparisons": fields,
        "numeric_pvp_fields_skipped": sorted(set(skipped_fields)),
        "sample_comparison": "exact float32/float64 component arithmetic with declared AmpSF",
        "conversion": "none: native SGN and FX/TOA retained",
    }


LAYOUT_PATHS = (
    "Data/Channel/SignalArrayByteOffset",
    "Data/Channel/PVPArrayByteOffset",
    "Data/SupportArray/ArrayByteOffset",
    "Data/NumCPHDChannels",
    "Data/NumSupportArrays",
)
LAYOUT_HEADERS = {
    f"{block}_BLOCK_{field}"
    for block in ("XML", "PVP", "SIGNAL", "SUPPORT")
    for field in ("SIZE", "BYTE_OFFSET")
}


def semantic(root):
    """Ignore only regenerated Data layout values and insignificant element indentation."""
    root = copy.deepcopy(root)
    for path in LAYOUT_PATHS:
        for node in root.findall("/".join("{*}" + part for part in path.split("/"))):
            node.text = "REGENERATED"

    def value(node):
        if not isinstance(node.tag, str):
            return ("comment", node.text)
        content = node.text or ""
        if len(node) and not content.strip():
            content = ""
        return (
            node.tag,
            sorted(node.attrib.items()),
            content,
            [
                (value(child), child.tail if child.tail and child.tail.strip() else "")
                for child in node
            ],
        )

    return value(root)


def compare_product(source, output, source_root, source_header, budget):
    """Compare bounded signal, PVP and support payloads after native round-trip."""
    root, header = inspect(output, budget)
    require(product_version(source) == product_version(output), "File type/version changed")
    require(semantic(root) == semantic(source_root), "Semantic metadata changed")
    require(
        {k: v for k, v in source_header.items() if k not in LAYOUT_HEADERS}
        == {k: v for k, v in header.items() if k not in LAYOUT_HEADERS},
        "Non-layout header changed",
    )
    a, b = regions(source_root, source_header), regions(root, header)
    require(len(a) == len(b), "Payload declaration count changed")
    total = 0
    with source.open("rb") as original, output.open("rb") as rewritten:
        for left, right in zip(a, b, strict=False):
            require(left[:4] == right[:4], "Payload dimensions changed")
            original.seek(left[4])
            rewritten.seek(right[4])
            remaining = left[2] * left[3]
            while remaining:
                size = min(remaining, budget)
                expected, actual = original.read(size), rewritten.read(size)
                require(
                    len(expected) == size and actual == expected, "Complete native payload mismatch"
                )
                remaining -= size
                total += size
    # Independently open rewritten product, in addition to raw preservation checks.
    with output.open("rb") as stream, cphd.Reader(stream):
        pass
    return root, header, total


def defects(validation):
    """Collect the independent validator findings for comparison."""
    return set(
        validation["consistency_failures"]
        + ["XSD: " + item for item in validation["schema_errors"]]
    )


def qualify(args):
    """Validate the input and optionally compare a bounded native round-trip."""
    report = {
        "report_version": 1,
        "tool_versions": {name: package_version(name) for name in ("sarkit", "numpy", "lxml")},
        "source_product": args.file.name,
        "source": {},
        "profile": {"status": "not_checked"},
        "comparison": {"status": "not_run"},
        "output": {"status": "not_requested"},
    }
    code = 0
    try:
        root, header = inspect(args.file, args.max_bytes)
        version = product_version(args.file)
        validation = validate(root, header, version)
        report["source"] = {
            "status": (
                "validation_failure"
                if validation["consistency_tool_errors"]
                else "defects"
                if defects(validation)
                else "passed"
            ),
            **validation,
        }
        code = 5 if validation["consistency_tool_errors"] else 3 if defects(validation) else 0
    except LimitError as error:
        report["source"] = {"status": "qualification_limit", "error": str(error)}
        return report, 4
    except Exception as error:
        report["source"] = {"status": "malformed_or_unreadable", "error": str(error)}
        return report, 3
    native = None
    try:
        native = Native(args.library, args.contract)
        native.open(args.file)
        report["profile"] = {
            "status": "supported",
            "domain": text(root, "Global/DomainType"),
            "sign": text(root, "Global/SGN"),
            "encoding": text(root, "Data/SignalArrayFormat"),
            "declared_amp_sf": root.find("./{*}PVP/{*}AmpSF") is not None,
        }
    except NativeError as error:
        status = (
            "unsupported"
            if error.status == 2
            else "malformed"
            if error.status == 6
            else "implementation_failure"
        )
        report["profile"] = {"status": status, "native_status": error.status, "error": str(error)}
        return report, (
            5
            if code == 5
            else 3
            if code == 3 or status == "malformed"
            else 4
            if status == "unsupported"
            else 5
        )
    except Exception as error:
        report["profile"] = {"status": "tool_failure", "error": str(error)}
        return report, 5
    try:
        payloads = regions(root, header)
        report["comparison"] = {
            "status": "passed",
            **compare_subset(native, args.file, root, payloads, args.vectors, args.max_bytes),
        }
        if args.roundtrip is not None:
            report["output"] = {"status": "writing"}
            native.copy(args.roundtrip, payloads, args.max_bytes)
            output_root, output_header = inspect(args.roundtrip, args.max_bytes)
            validation_out = validate(output_root, output_header, product_version(args.roundtrip))
            introduced = sorted(defects(validation_out) - defects(validation))
            report["output"] = {
                "status": "new_defects" if introduced else "validating_preservation",
                "validation": validation_out,
                "new_defects": introduced,
                "preserved_source_defects": sorted(defects(validation_out) & defects(validation)),
            }
            _, _, total = compare_product(args.file, args.roundtrip, root, header, args.max_bytes)
            report["output"].update(
                {
                    "status": "new_defects" if introduced else "preserved",
                    "native_bytes": total,
                    "semantic_metadata": "preserved",
                }
            )
            if introduced or validation_out["consistency_tool_errors"]:
                code = 5
    except LimitError as error:
        stage = "output" if report["output"]["status"] != "not_requested" else "comparison"
        report[stage].update({"status": "qualification_limit", "error": str(error)})
        code = code or 4
    except Exception as error:
        stage = (
            "output"
            if args.roundtrip and report["output"]["status"] != "not_requested"
            else "comparison"
        )
        report[stage].update({"status": "failure", "error": str(error)})
        if isinstance(error, NativeError):
            report[stage]["native_status"] = error.status
        code = 5
    finally:
        try:
            native.close()
        except Exception as error:
            report["close"] = {"status": "failure", "error": str(error)}
            code = 5
    return report, code


def main():
    """Run the cphd compat qualification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=pathlib.Path, required=True)
    parser.add_argument(
        "--library", type=pathlib.Path, required=True, help="Matching libcurf_cphd.so"
    )
    parser.add_argument(
        "--contract", type=pathlib.Path, required=True, help="Matching curf/contract.h"
    )
    parser.add_argument(
        "--report", type=pathlib.Path, required=True, help="New JSON report (exclusive creation)"
    )
    parser.add_argument(
        "--roundtrip", type=pathlib.Path, help="Opt in: create this new CPHD output"
    )
    parser.add_argument(
        "--vectors",
        type=int,
        default=8,
        help="Maximum vectors sampled at each end of every channel",
    )
    parser.add_argument(
        "--max-bytes", type=int, default=64 << 20, help="Per-buffer/XML byte limit, default 64 MiB"
    )
    args = parser.parse_args()
    if args.vectors <= 0 or args.max_bytes <= 0:
        parser.error("--vectors and --max-bytes must be positive")
    paths = [args.file.resolve(), args.report.resolve()]
    if args.roundtrip:
        paths.append(args.roundtrip.resolve())
    if len(set(paths)) != len(paths):
        parser.error("Input, report and output must be distinct")
    # Check symlinks explicitly; native exclusive publication also closes the output race.
    if (
        args.report.is_symlink()
        or args.report.exists()
        or (args.roundtrip and (args.roundtrip.exists() or args.roundtrip.is_symlink()))
    ):
        parser.error("Report/output already exists; refusing overwrite")
    try:
        with args.report.open("x") as stream:
            report, code = qualify(args)
            report["exit_status"] = code
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except OSError as error:
        parser.exit(2, f"Report/output access error: {error}\n")
    print(
        f"Source: {report['source']['status']}; profile: {report['profile']['status']}; "
        f"comparison: {report['comparison']['status']}; output: {report['output']['status']}; "
        f"exit: {code}"
    )
    return code


if __name__ == "__main__":
    sys.exit(main())
