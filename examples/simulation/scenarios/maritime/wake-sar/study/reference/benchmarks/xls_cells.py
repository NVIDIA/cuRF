# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read the cells of a legacy Excel (BIFF8 .xls) workbook without third-party packages.

Used only to transcribe the Tokyo 2015 KCS Case 2.1 sheets into CSV (README.md). It parses the OLE2
container and the BIFF8 cell records (numbers, RK, MULRK, shared strings, cached formula results);
it never evaluates formulas or macros. Run with ``python -I xls_cells.py FILE``.
"""

import struct
import sys

FREE, END = 0xFFFFFFFF, 0xFFFFFFFE


def ole_stream(data: bytes, names=("Workbook", "Book")) -> bytes:
    if data[:8] != bytes.fromhex("d0cf11e0a1b11ae1"):
        raise ValueError("not an OLE2 file")
    ssz = 1 << struct.unpack_from("<H", data, 30)[0]
    nfat, dir_start = struct.unpack_from("<II", data, 44)
    difat_start, ndifat = struct.unpack_from("<II", data, 68)
    sec = lambda i: data[512 + i * ssz: 512 + (i + 1) * ssz]
    fat_secs = list(struct.unpack_from("<109I", data, 76))
    s = difat_start
    for _ in range(ndifat):
        block = struct.unpack(f"<{ssz // 4}I", sec(s))
        fat_secs += block[:-1]
        s = block[-1]
    fat_secs = [x for x in fat_secs if x not in (FREE, END)][:nfat]
    fat = []
    for f in fat_secs:
        fat += struct.unpack(f"<{ssz // 4}I", sec(f))

    def chain(start):
        out, s, seen = [], start, set()
        while s not in (FREE, END) and s < len(fat) and s not in seen:
            seen.add(s)
            out.append(sec(s))
            s = fat[s]
        return b"".join(out)

    directory = chain(dir_start)
    for k in range(len(directory) // 128):
        e = directory[k * 128:(k + 1) * 128]
        nlen = struct.unpack_from("<H", e, 64)[0]
        name = e[:max(nlen - 2, 0)].decode("utf-16-le", "replace")
        start, size = struct.unpack_from("<II", e, 116)
        if name in names:
            if size < 4096:
                raise ValueError("workbook in the mini stream: not supported")
            return chain(start)[:size]
    raise ValueError("no workbook stream")


def rk_value(rk: int) -> float:
    if rk & 2:
        v = float(rk >> 2 if rk < 0x80000000 else (rk >> 2) - (1 << 30))
    else:
        v = struct.unpack("<d", struct.pack("<Q", (rk & 0xFFFFFFFC) << 32))[0]
    return v / 100.0 if rk & 1 else v


def read_sst(chunks):
    """Shared strings from the SST record and its CONTINUE records."""
    buf = chunks[0]
    _, unique = struct.unpack_from("<II", buf, 0)
    pos, ci, out = 8, 0, []

    def need(n):
        nonlocal buf, pos, ci
        if pos + n > len(buf):
            ci += 1
            buf, pos = chunks[ci], 0

    for _ in range(unique):
        need(3)
        cch, flags = struct.unpack_from("<HB", buf, pos)
        pos += 3
        runs = ext = 0
        if flags & 8:
            need(2)
            runs = struct.unpack_from("<H", buf, pos)[0]
            pos += 2
        if flags & 4:
            need(4)
            ext = struct.unpack_from("<I", buf, pos)[0]
            pos += 4
        text, wide, left = [], flags & 1, cch
        while left:
            if pos >= len(buf):
                ci += 1
                buf, pos = chunks[ci], 0
                wide = buf[pos] & 1
                pos += 1
            width = 2 if wide else 1
            take = min(left, (len(buf) - pos) // width)
            raw = buf[pos:pos + take * width]
            text.append(raw.decode("utf-16-le" if wide else "latin-1", "replace"))
            pos += take * width
            left -= take
        skip = 4 * runs + ext
        while skip:
            step = min(skip, len(buf) - pos)
            pos += step
            skip -= step
            if skip:
                ci += 1
                buf, pos = chunks[ci], 0
        out.append("".join(text))
    return out


def cells(path):
    wb = ole_stream(open(path, "rb").read())
    recs, p = [], 0
    while p + 4 <= len(wb):
        rid, ln = struct.unpack_from("<HH", wb, p)
        recs.append((rid, wb[p + 4:p + 4 + ln]))
        p += 4 + ln
    sst, sheets = [], []
    for i, (rid, d) in enumerate(recs):
        if rid == 0x00FC:
            chunks = [d]
            j = i + 1
            while j < len(recs) and recs[j][0] == 0x003C:
                chunks.append(recs[j][1])
                j += 1
            sst = read_sst(chunks)
        elif rid == 0x0085:
            n, f = d[6], d[7]
            sheets.append(d[8:8 + n * (2 if f & 1 else 1)].decode("utf-16-le" if f & 1 else "latin-1"))
    out, sheet, depth = [], -1, 0
    for rid, d in recs:
        if rid == 0x0809:
            depth += 1
            if depth == 1 and struct.unpack_from("<H", d, 2)[0] == 0x0010:
                sheet += 1
            continue
        if rid == 0x000A:
            depth -= 1
            continue
        if sheet < 0:
            continue
        name = sheets[sheet] if sheet < len(sheets) else str(sheet)
        if rid == 0x0203:
            r, c, _, v = struct.unpack_from("<HHHd", d)
            out.append((name, r, c, v))
        elif rid == 0x027E:
            r, c, _, rk = struct.unpack_from("<HHHI", d)
            out.append((name, r, c, rk_value(rk)))
        elif rid == 0x00BD:
            r, c0 = struct.unpack_from("<HH", d)
            n = (len(d) - 6) // 6
            for k in range(n):
                rk = struct.unpack_from("<I", d, 4 + 6 * k + 2)[0]
                out.append((name, r, c0 + k, rk_value(rk)))
        elif rid == 0x00FD:
            r, c, _, idx = struct.unpack_from("<HHHI", d)
            out.append((name, r, c, sst[idx] if idx < len(sst) else "?"))
        elif rid == 0x0006:
            r, c, _ = struct.unpack_from("<HHH", d)
            if d[12:14] != b"\xff\xff":
                out.append((name, r, c, struct.unpack_from("<d", d, 6)[0]))
    return out


if __name__ == "__main__":
    for name, r, c, v in cells(sys.argv[1]):
        print(f"{name}\t{r}\t{c}\t{v!r}")
