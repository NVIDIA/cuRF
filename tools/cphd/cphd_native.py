# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private qualification-only ctypes access; contract checked before layout access."""

import ctypes as ct
import re


class Device(ct.Structure):
    """Mirror the DLPack device record for the host qualification tool."""

    _fields_ = [("kind", ct.c_int32), ("id", ct.c_int32)]


class Dtype(ct.Structure):
    """Mirror the DLPack scalar type record."""

    _fields_ = [("code", ct.c_uint8), ("bits", ct.c_uint8), ("lanes", ct.c_uint16)]


class Tensor(ct.Structure):
    """Describe borrowed payload and host axes for synchronous native I/O."""

    _fields_ = [
        ("data", ct.c_void_p),
        ("device", Device),
        ("ndim", ct.c_int32),
        ("dtype", Dtype),
        ("shape", ct.POINTER(ct.c_int64)),
        ("strides", ct.POINTER(ct.c_int64)),
        ("offset", ct.c_uint64),
    ]


class Error(ct.Structure):
    """Mirror the bounded native diagnostic record."""

    _fields_ = [
        ("domain", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("native", ct.c_int64),
        ("operation", ct.c_char * 64),
        ("message", ct.c_char * 512),
    ]


class String(ct.Structure):
    """Borrow a native string extent without assuming null termination."""

    _fields_ = [("data", ct.c_void_p), ("size", ct.c_uint64)]


class Entry(ct.Structure):
    """Mirror one structured CPHD metadata entry."""

    _fields_ = [
        ("parent", ct.c_uint64),
        ("kind", ct.c_uint32),
        ("name", String),
        ("value", String),
    ]


class NativeError(RuntimeError):
    """Report a native CPHD failure with its original status and diagnostic."""

    def __init__(self, status, error):
        self.status = status
        super().__init__(f"cuRF status {status}: {error.message.decode(errors='replace')}")


class Native:
    """Borrow one file and expose only synchronous host qualification operations."""

    def __init__(self, library, contract):
        self.lib = ct.CDLL(str(library.resolve()))
        processing = ct.CDLL(str(library.resolve().parent / "libcurf_processing.so"))
        expected = re.search(
            r'#define CURF_CONTRACT_DIGEST "([0-9a-f]{64})"', contract.read_text()
        )[1].encode()
        for owner, symbol in (
            (processing, "curf_contract_digest"),
            (self.lib, "curf_io_contract_digest"),
        ):
            function = getattr(owner, symbol)
            function.restype = ct.c_char_p
            if function() != expected:
                raise RuntimeError("Contract mismatch before layout access")
        ptr, u64, i64 = ct.c_void_p, ct.c_uint64, ct.c_int64
        signatures = {
            "open": [ptr, u64, ct.POINTER(ptr)],
            "close": [ct.POINTER(ptr)],
            "get_product_metadata": [ptr, ct.POINTER(ct.POINTER(Entry)), ct.POINTER(u64)],
            "writer_create": [ptr, u64, ct.POINTER(Entry), u64, ct.POINTER(ptr), ct.c_uint32],
            "writer_close": [ct.POINTER(ptr)],
            "writer_finalize": [ptr],
            "read_signal_host": [ptr, ct.POINTER(Tensor), i64, i64, i64],
            "read_pvp_field": [ptr, ct.POINTER(Tensor), i64, i64, i64, ptr, u64],
        }
        for name in ("stored_signal", "pvp_records", "support_array"):
            for direction in ("read", "write"):
                signatures[f"{direction}_{name}"] = [ptr, ptr, u64, i64, i64, i64]
        for name, signature in signatures.items():
            function = getattr(self.lib, "curf_cphd_" + name)
            function.argtypes = signature + [ct.POINTER(Error)]
            function.restype = ct.c_int32
        self.handle = ptr()

    def call(self, name, *args):
        """Invoke a native entry point and raise on reported failure."""
        error = Error()
        status = getattr(self.lib, "curf_cphd_" + name)(*args, ct.byref(error))
        if status:
            raise NativeError(status, error)

    def open(self, path):
        """Open the selected CPHD input and retain its native file handle."""
        encoded = bytes(path.resolve())
        self.call("open", encoded, len(encoded), ct.byref(self.handle))

    def close(self):
        """Close the owned native file handle explicitly."""
        self.call("close", ct.byref(self.handle))

    def raw(self, kind, index, first, count, size):
        """Read a bounded native payload extent without decoding it."""
        output = ct.create_string_buffer(size)
        self.call("read_" + kind, self.handle, output, size, index, first, count)
        return output.raw

    def array(self, output, channel, first, count, field=None):
        """Keep numpy storage and shape alive through the synchronous C call."""
        shape = (ct.c_int64 * output.ndim)(*output.shape)
        code = {"c": 5, "f": 2, "i": 0, "u": 1}[output.dtype.kind]
        tensor = Tensor(
            output.ctypes.data,
            Device(1, 0),
            output.ndim,
            Dtype(code, output.dtype.itemsize * 8, 1),
            shape,
            None,
            0,
        )
        if field is None:
            self.call("read_signal_host", self.handle, ct.byref(tensor), channel, first, count)
        else:
            name = field.encode()
            self.call(
                "read_pvp_field",
                self.handle,
                ct.byref(tensor),
                channel,
                first,
                count,
                name,
                len(name),
            )

    def copy(self, destination, regions, budget):
        """Use the native writer exclusively; retain only one bounded whole-row chunk."""
        entries, count = ct.POINTER(Entry)(), ct.c_uint64()
        self.call("get_product_metadata", self.handle, ct.byref(entries), ct.byref(count))
        writer = ct.c_void_p()
        encoded = bytes(destination.resolve())
        self.call("writer_create", encoded, len(encoded), entries, count, ct.byref(writer), 0)
        try:
            for kind, index, rows, stride, _ in regions:
                chunk = budget // stride
                if not chunk:
                    raise ValueError("One complete payload row exceeds --max-bytes")
                for first in range(0, rows, chunk):
                    size = min(chunk, rows - first)
                    raw = self.raw(kind, index, first, size, size * stride)
                    self.call("write_" + kind, writer, raw, len(raw), index, first, size)
            self.call("writer_finalize", writer)
        finally:
            self.call("writer_close", ct.byref(writer))
