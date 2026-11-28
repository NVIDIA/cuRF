# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare bounded real CPHD reads with independent ElementTree/struct interpretation."""

import argparse
import ctypes as ct
import json
import math
import pathlib
import re
import struct
import xml.etree.ElementTree as ET

from cphd_native import Device, Dtype, Error, Tensor


def round32(value):
    """Round to binary32 independently of native signal decoding."""
    return struct.unpack("=f", struct.pack("=f", value))[0]


def main():
    """Run the cphd decode probe qualification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=pathlib.Path, required=True)
    parser.add_argument("--contract", type=pathlib.Path, required=True)
    parser.add_argument("--file", type=pathlib.Path, required=True)
    parser.add_argument("--channel", type=int, default=0)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--device", action="store_true", help="Qualify CUDA read/decode as well")
    args = parser.parse_args()
    library = ct.CDLL(str(args.library.resolve()))
    expected = re.search(
        r'#define CURF_CONTRACT_DIGEST "([0-9a-f]{64})"', args.contract.read_text()
    )[1].encode()
    processing = ct.CDLL(str(args.library.resolve().parent / "libcurf_processing.so"))
    for owner, bootstrap in (
        (processing, "curf_contract_digest"),
        (library, "curf_io_contract_digest"),
    ):
        function = getattr(owner, bootstrap)
        function.restype = ct.c_char_p
        assert function() == expected, "Contract mismatch before layout access"
    error = Error()
    handle = ct.c_void_p()
    library.curf_cphd_open.argtypes = [
        ct.c_void_p,
        ct.c_uint64,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(Error),
    ]
    library.curf_cphd_close.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(Error)]
    read_types = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_uint64,
        ct.c_int64,
        ct.c_int64,
        ct.c_int64,
        ct.POINTER(Error),
    ]
    library.curf_cphd_read_stored_signal.argtypes = read_types
    library.curf_cphd_read_pvp_records.argtypes = read_types
    library.curf_cphd_read_signal_host.argtypes = [
        ct.c_void_p,
        ct.POINTER(Tensor),
        ct.c_int64,
        ct.c_int64,
        ct.c_int64,
        ct.POINTER(Error),
    ]

    runtime = None
    if args.device:
        runtime = ct.CDLL("libcudart.so.13")
        runtime.cudaMalloc.argtypes = [ct.POINTER(ct.c_void_p), ct.c_size_t]
        runtime.cudaFree.argtypes = [ct.c_void_p]
        runtime.cudaMemcpy.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int]
        runtime.cudaStreamSynchronize.argtypes = [ct.c_void_p]
        library.curf_cphd_read_signal_device.argtypes = [
            ct.c_void_p,
            ct.POINTER(Tensor),
            ct.c_int64,
            ct.c_int64,
            ct.c_int64,
            ct.c_void_p,
            ct.POINTER(Error),
        ]

    def checked(status):
        assert status == 0, (status, error.domain, error.native, error.operation, error.message)

    with args.file.open("rb") as stream:
        header = {}
        assert stream.readline().strip() == b"CPHD/1.1.0"
        while True:
            line = stream.readline()
            if line == b"\x0c\n":
                break
            assert line, "Missing header terminator"
            key, value = line.split(b":=", 1)
            header[key.strip().decode()] = value.strip().decode()
        stream.seek(int(header["XML_BLOCK_BYTE_OFFSET"]))
        root = ET.fromstring(stream.read(int(header["XML_BLOCK_SIZE"])))
        ns = {"c": "http://api.nsgreg.nga.mil/schema/cphd/1.1.0"}
        data = root.find("c:Data", ns)
        encoding = data.findtext("c:SignalArrayFormat", namespaces=ns)
        width, component_format = {"CF8": (8, ">f"), "CI4": (4, ">h"), "CI2": (2, ">b")}[encoding]
        channel = data.findall("c:Channel", ns)[args.channel]
        samples = int(channel.findtext("c:NumSamples", namespaces=ns))
        vectors = int(channel.findtext("c:NumVectors", namespaces=ns))
        assert 0 <= args.first <= vectors and 0 < args.count <= vectors - args.first
        signal_bytes = args.count * samples * width
        assert signal_bytes <= 64 << 20, "Select at most 64 MiB for this qualification"
        pvp_stride = int(data.findtext("c:NumBytesPVP", namespaces=ns))
        pvp_bytes = args.count * pvp_stride
        signal_offset = int(header["SIGNAL_BLOCK_BYTE_OFFSET"]) + int(
            channel.findtext("c:SignalArrayByteOffset", namespaces=ns)
        )
        pvp_offset = int(header["PVP_BLOCK_BYTE_OFFSET"]) + int(
            channel.findtext("c:PVPArrayByteOffset", namespaces=ns)
        )
        stream.seek(signal_offset + args.first * samples * width)
        stored = stream.read(signal_bytes)
        stream.seek(pvp_offset + args.first * pvp_stride)
        records = stream.read(pvp_bytes)
        assert len(stored) == signal_bytes and len(records) == pvp_bytes
        scales = [1.0] * args.count
        amp = root.find("c:PVP/c:AmpSF", ns)
        if amp is not None:
            assert amp.findtext("c:Format", namespaces=ns) == "F8"
            offset = int(amp.findtext("c:Offset", namespaces=ns)) * 8
            scales = [
                struct.unpack_from(">d", records, p * pvp_stride + offset)[0]
                for p in range(args.count)
            ]
    path = str(args.file).encode()
    checked(library.curf_cphd_open(path, len(path), ct.byref(handle), ct.byref(error)))
    try:
        for function, original in (
            ("curf_cphd_read_stored_signal", stored),
            ("curf_cphd_read_pvp_records", records),
        ):
            output = ct.create_string_buffer(len(original))
            checked(
                getattr(library, function)(
                    handle,
                    output,
                    len(original),
                    args.channel,
                    args.first,
                    args.count,
                    ct.byref(error),
                )
            )
            assert output.raw == original, "Stored bytes changed"
        errors = {}
        for bits, scalar in ((64, ct.c_float), (128, ct.c_double)):
            values = (scalar * (args.count * samples * 2))()
            shape = (ct.c_int64 * 2)(args.count, samples)
            output = Tensor(
                ct.cast(values, ct.c_void_p), Device(1, 0), 2, Dtype(5, bits, 1), shape, None, 0
            )
            checked(
                library.curf_cphd_read_signal_host(
                    handle, ct.byref(output), args.channel, args.first, args.count, ct.byref(error)
                )
            )
            if runtime is not None:
                device = ct.c_void_p()
                assert runtime.cudaMalloc(ct.byref(device), ct.sizeof(values)) == 0
                try:
                    output.data = device.value
                    output.device = Device(2, 0)
                    checked(
                        library.curf_cphd_read_signal_device(
                            handle,
                            ct.byref(output),
                            args.channel,
                            args.first,
                            args.count,
                            None,
                            ct.byref(error),
                        )
                    )
                    assert runtime.cudaStreamSynchronize(None) == 0
                    assert runtime.cudaMemcpy(values, device, ct.sizeof(values), 2) == 0
                finally:
                    assert runtime.cudaFree(device) == 0
            worst = 0.0
            for i, decoded in enumerate(values):
                source = struct.unpack_from(component_format, stored, i * (width // 2))[0]
                scale = scales[i // (samples * 2)]
                reference = round32(source * round32(scale)) if bits == 64 else source * scale
                assert math.isfinite(reference), (
                    "This real-data qualification expects finite samples"
                )
                worst = max(worst, abs(decoded - reference))
            assert worst == 0.0, (bits, worst)
            errors[str(bits)] = worst
        print(
            json.dumps(
                {
                    "file": args.file.name,
                    "channel": args.channel,
                    "first": args.first,
                    "vectors": args.count,
                    "samples": samples,
                    "signal_bytes": signal_bytes,
                    "pvp_bytes": pvp_bytes,
                    "declared_sign": root.findtext("c:Global/c:SGN", namespaces=ns),
                    "amp_sf": amp is not None,
                    "encoding": encoding,
                    "decode_route": "device" if args.device else "host",
                    "max_component_errors": errors,
                },
                indent=2,
            )
        )
    finally:
        checked(library.curf_cphd_close(ct.byref(handle), ct.byref(error)))
        assert handle.value is None


if __name__ == "__main__":
    main()
