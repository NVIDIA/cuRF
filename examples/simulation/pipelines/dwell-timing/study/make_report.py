# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Build the dwell-timing PDF: real-time margins, what fits in one second, scaling
and example range-Doppler maps.

Reads sweep results (sweep.py, results.jsonl) and RDM cases (rdm_gallery.py, .npz);
needs numpy, matplotlib and reportlab and touches no GPU.

    python make_report.py --timing RUN [--timing RUN ...] [--before RUN] [--middle RUN] \
        [--cpi RUN] [--closed-loop RUN] --rdm RUN --out FILE.pdf

Later --timing runs override earlier ones point by point. --before names the run
measured before the point-target work and --middle the one after the launch fix;
both are shown beside the current targets-only times. --cpi names a CPI sweep
(sweep.py --plan cpi) and adds its page: per-CPI time and real-time factor against
the CPI length, by block size and clutter. --closed-loop names a closed-loop sweep
(sweep.py --plan closed-loop --open-loop RUN) and adds its page: dwell rate and re-arm
time against the CPI length, by target count and clutter, beside one CPI per process.
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import letter  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import inch  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

HERE = Path(__file__).resolve().parents[1]
OUTPUT = HERE / "data/output"
PRF_HZ = 2000.0

# Reference palette (dataviz skill, light mode).
SURFACE = "#fcfcfb"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
BLUES = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
RAMP = LinearSegmentedColormap.from_list("blues", BLUES)
# Range-Doppler maps: the same blue hue, dark (noise) to light (strong returns).
RDM_RAMP = LinearSegmentedColormap.from_list(
    "rdm", ["#06101f", "#0d366b", "#184f95", "#2a78d6", "#6da7ec", "#cde2fb", "#ffffff"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
})


# --------------------------------------------------------------------------- data
def key(point):
    return (point["pulses"], round(point["chip_s"] * 1e9), point["targets"], point["patches"],
            point.get("code", "barker13"), point.get("chips", 13),
            point.get("blocks_in_flight", 1), bool(point.get("cuda_graphs", False)))


def load_runs(names):
    results = {}
    for name in names:
        for line in (OUTPUT / name / "results.jsonl").read_text().splitlines():
            row = json.loads(line)
            if "error" not in row:
                results[key(row["point"])] = row
    return results


def ms(results, pulses=64, chip=25, targets=10, patches=100_000, code="barker13", chips=13):
    row = results.get((pulses, chip, targets, patches, code, chips, 1, False))
    return None if row is None else row["steady_median_s"] * 1e3


def realtime(pulses, t_ms):
    return pulses / PRF_HZ * 1e3 / t_ms


def fmt_ms(value):
    return "-" if value is None else (f"{value:.2f}" if value < 10 else f"{value:.1f}")


def fmt_count(n):
    if n >= 1e6:
        return f"{n / 1e6:g}M"
    if n >= 1e3:
        return f"{n / 1e3:g}k"
    return f"{n:g}"


def load_cpi(name):
    """CPI sweep rows keyed by (P_cpi, block, patches); failed points are left out."""
    rows = {}
    for line in (OUTPUT / name / "results.jsonl").read_text().splitlines():
        row = json.loads(line)
        if "error" not in row and row.get("mode") == "cpi":
            p = row["point"]
            rows[(p["cpi"], p["block"], p["patches"])] = row
    return rows


def load_closed_loop(name):
    """Closed-loop sweep rows keyed by (P_cpi, targets, patches); failed points are left out."""
    rows = {}
    for line in (OUTPUT / name / "results.jsonl").read_text().splitlines():
        row = json.loads(line)
        if "error" not in row and row.get("mode") == "closed-loop":
            p = row["point"]
            rows[(p["cpi"], p["targets"], p["patches"])] = row
    return rows


# ------------------------------------------------------------------------ figures
def save(fig, path):
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_realtime(results, path):
    """Real-time factor against clutter for 16, 64 and 256 pulses (100 targets, 25 ns)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1.15, 1]})
    patches = [10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000]
    t = [ms(results, patches=n) for n in patches]
    x = [n for n, v in zip(patches, t) if v]
    y = [realtime(64, v) for v in t if v]
    a.plot(x, y, color=SERIES[0], marker="o")
    a.axhline(1.0, color=INK2, linewidth=1, linestyle="--")
    a.fill_between([6e3, 5e6], 1.0, 100, color=SERIES[2], alpha=0.07, linewidth=0)
    a.text(1.0e4, 0.82, "real time", fontsize=7.5, color=INK2, va="top")
    # Crossing by linear interpolation of time in patch count.
    for (n0, t0), (n1, t1) in zip(zip(x, t), zip(x[1:], t[1:])):
        if t0 <= 32.0 < t1:
            cross = n0 + (32.0 - t0) * (n1 - n0) / (t1 - t0)
            a.axvline(cross, color=MUTED, linewidth=0.8, linestyle=":")
            a.annotate(f"real-time limit\n~{cross / 1e3:.0f}k patches", (cross, 3.0),
                       xytext=(cross * 1.15, 6), fontsize=7.5, color=INK)
    for n, v in zip(x, y):
        a.annotate(f"{v:.1f}x", (n, v), xytext=(0, 7), textcoords="offset points",
                   ha="center", fontsize=7, color=INK2)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(6e3, 5e6)
    a.set_ylim(0.2, 40)
    a.set_xlabel("clutter patches per pulse")
    a.set_ylabel("real-time factor (x)")
    a.set_title("64-pulse dwell, 10 targets, 25 ns chips")
    a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt_count(v)))

    labels = ["none", "10k", "100k", "1M"]
    for i, pulses in enumerate((16, 64, 256)):
        vals = [ms(results, pulses=pulses, targets=100, patches=n)
                for n in (0, 10_000, 100_000, 1_000_000)]
        rt = [realtime(pulses, v) if v else np.nan for v in vals]
        b.plot(range(4), rt, color=SERIES[i], marker="o", label=f"{pulses} pulses")
    b.axhline(1.0, color=INK2, linewidth=1, linestyle="--")
    b.fill_between([-0.3, 3.3], 1.0, 1000, color=SERIES[2], alpha=0.07, linewidth=0)
    b.set_xticks(range(4), labels)
    b.set_xlim(-0.3, 3.3)
    b.set_yscale("log")
    b.set_ylim(0.2, 400)
    b.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    b.set_xlabel("clutter patches per pulse")
    b.set_title("100 targets, by dwell length")
    b.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return save(fig, path)


def fig_chip_heatmap(results, path):
    chips = [10, 25, 50, 100, 200]
    patches = [0, 10_000, 100_000, 1_000_000]
    grid = np.full((len(chips), len(patches)), np.nan)
    for i, c in enumerate(chips):
        for j, n in enumerate(patches):
            v = ms(results, pulses=64, chip=c, targets=100, patches=n)
            if v:
                grid[i, j] = v
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    ax.grid(False)
    im = ax.imshow(np.log10(grid), cmap=RAMP, aspect="auto", vmin=-0.5, vmax=2.0)
    for i in range(len(chips)):
        for j in range(len(patches)):
            v = grid[i, j]
            if np.isfinite(v):
                dark = np.log10(v) > 1.0
                ax.text(j, i, f"{v:.1f} ms\n{realtime(64, v):.1f}x", ha="center", va="center",
                        fontsize=7, color="white" if dark else INK)
    ax.set_xticks(range(len(patches)), ["none", "10k", "100k", "1M"])
    ax.set_yticks(range(len(chips)), [f"{c} ns ({math.ceil(40e-6 / (c * 1e-9))} samples)"
                                      for c in chips])
    ax.set_xlabel("clutter patches per pulse")
    ax.set_title("64 pulses, 100 targets: ms per dwell\nand real-time factor")
    fig.tight_layout()
    return save(fig, path)


def fig_scaling(results, path):
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.4))
    p = [16, 32, 64, 128, 256, 512]
    axes[0].plot(p, [ms(results, pulses=v) for v in p], color=SERIES[0], marker="o")
    axes[0].set_xscale("log", base=2)
    axes[0].set_yscale("log")
    axes[0].set_xticks(p, [str(v) for v in p])
    axes[0].yaxis.set_major_locator(matplotlib.ticker.FixedLocator([2, 5, 10, 20, 50]))
    axes[0].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].set_xlabel("pulses per dwell")
    axes[0].set_ylabel("ms per dwell")
    axes[0].set_title("Linear in pulses")

    n = [13, 64, 256, 1024]
    axes[1].plot(n, [ms(results, code="p4", chips=v) for v in n], color=SERIES[0], marker="o")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(n, [str(v) for v in n])
    axes[1].set_xlabel("P4 code length (chips)")
    axes[1].set_title("Code length")

    t = [1, 10, 100, 1000, 3000]
    axes[2].plot(t, [ms(results, targets=v) for v in t], color=SERIES[0], marker="o")
    axes[2].set_xscale("log")
    axes[2].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axes[2].set_xlabel("point targets")
    axes[2].set_title("Targets (with 100k patches)")
    for ax in axes:
        ax.set_ylim(bottom=0 if ax is not axes[0] else None)
    fig.text(0.01, -0.04, "Around the base point: 64 pulses, 25 ns Barker-13, 10 targets, "
             "100k patches.", fontsize=7.5, color=INK2)
    fig.tight_layout()
    return save(fig, path)


def fig_targets(current, before, path, middle=None):
    """Targets-only dwell time against target count, per pulse count: now solid, the
    original dashed and the intermediate fix dotted."""
    fig, ax = plt.subplots(figsize=(3.7, 2.7))
    targets = [10, 100, 1000]
    for i, pulses in enumerate((16, 64, 256)):
        now = [ms(current, pulses=pulses, targets=t, patches=0) for t in targets]
        ax.plot(targets, now, color=SERIES[i], marker="o", label=f"{pulses} pulses")
        if before:
            old = [ms(before, pulses=pulses, targets=t, patches=0) for t in targets]
            ax.plot(targets, old, color=SERIES[i], marker="o", markerfacecolor=SURFACE,
                    linestyle="--", linewidth=1.2)
        if middle:
            mid = [ms(middle, pulses=pulses, targets=t, patches=0) for t in targets]
            ax.plot(targets, mid, color=SERIES[i], marker="s", markersize=4,
                    markerfacecolor=SURFACE, linestyle=":", linewidth=1.2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("point targets (no clutter)")
    ax.set_ylabel("ms per dwell")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    title = "Targets only"
    if before and middle:
        title += ": now solid,\nlaunch fix dotted, original dashed"
    elif before:
        title += ": solid after fix, dashed before"
    ax.set_title(title)
    ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    return save(fig, path)


def fig_cpi(rows, path):
    """Per-CPI time and real-time factor against P_cpi: color is clutter, dash is block size."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.9))
    lengths = sorted({k[0] for k in rows})
    series = ((SERIES[0], 0, "no clutter"), (SERIES[1], 100_000, "100k patches"))
    for color, patches, clutter in series:
        for style, block in (("-", 64), ("--", 512)):
            x = [c for c in lengths if (c, block, patches) in rows]
            if not x:
                continue
            t = [rows[(c, block, patches)]["median"]["cpi_gpu_s"] * 1e3 for c in x]
            rt = [rows[(c, block, patches)]["real_time_factor"] for c in x]
            label = f"{clutter}, blocks of {block}"
            a.plot(x, t, color=color, linestyle=style, marker="o", label=label)
            b.plot(x, rt, color=color, linestyle=style, marker="o", label=label)
    for ax in (a, b):
        ax.set_xscale("log", base=2)
        ax.set_xticks(lengths, [f"{c:,}" for c in lengths])
        ax.set_xlabel("pulses per CPI")
    a.set_yscale("log")
    a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_ylabel("ms per CPI (first push to map)")
    a.set_title("CPI time")
    b.set_yscale("log")
    b.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    b.axhline(1.0, color=INK2, linewidth=1, linestyle=":")
    b.set_ylabel("radar time / CPI time")
    b.set_title("Real-time factor")
    b.legend(fontsize=7, loc="center right")
    fig.text(0.01, -0.04, "10 Swerling-1 targets, Barker-13 at 25 ns (1601 samples), PRF 2 kHz; "
             "median of 3 processes. Dotted line: real time.", fontsize=7.5, color=INK2)
    fig.tight_layout()
    return save(fig, path)


def fig_closed_loop(rows, path):
    """Dwell rate and re-arm host time against P_cpi: color is clutter, dash is target count.
    Left, the open-loop rate (1 / CPI time, one CPI per process) is drawn thin and dotted.
    Right, the median re-arm over all dwells with a bar to p90, and the medians of the re-arms
    that keep the code and that replace it as small markers."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.3))
    lengths = sorted({k[0] for k in rows})
    series = ((SERIES[0], 0, "no clutter"), (SERIES[1], 100_000, "100k patches"))
    for color, patches, clutter in series:
        for style, marker, targets in (("-", "o", 10), ("--", "s", 100)):
            x = [c for c in lengths if (c, targets, patches) in rows]
            if not x:
                continue
            label = f"{clutter}, {targets} targets"
            rate = [rows[(c, targets, patches)]["median"]["dwell_rate_hz"] for c in x]
            a.plot(x, rate, color=color, linestyle=style, marker=marker, label=label)
            opened = [(c, rows[(c, targets, patches)].get("open_loop")) for c in x]
            opened = [(c, 1 / o["cpi_gpu_s"]) for c, o in opened if o]
            if opened:
                a.plot(*zip(*opened), color=color, linestyle=":", linewidth=1.1, marker=marker,
                       markersize=4, markerfacecolor=SURFACE)
            m = [rows[(c, targets, patches)]["median"] for c in x]
            med = np.array([v["rearm_median_s"] for v in m]) * 1e6
            p90 = np.array([v["rearm_p90_s"] for v in m]) * 1e6
            b.errorbar(x, med, yerr=[np.zeros_like(med), p90 - med], color=color,
                       linestyle=style, marker=marker, capsize=2.5, elinewidth=0.8, label=label)
            for key, sign in (("rearm_same_code_median_s", "v"), ("rearm_chips_median_s", "^")):
                b.plot(x, [v[key] * 1e6 for v in m], linestyle="none", marker=sign,
                       markersize=4, color=color, alpha=0.8)
    for ax in (a, b):
        ax.set_xscale("log", base=2)
        ax.set_xticks(lengths, [f"{c:,}" for c in lengths])
        ax.set_xlabel("pulses per CPI (one dwell)")
    a.set_yscale("log")
    a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_ylabel("dwells per second")
    a.set_title("Dwell rate")
    a.legend(handles=[
        matplotlib.lines.Line2D([], [], color=INK2, marker="o", label="closed loop, re-armed"),
        matplotlib.lines.Line2D([], [], color=INK2, linestyle=":", linewidth=1.1, marker="o",
                                markersize=4, markerfacecolor=SURFACE,
                                label="1 / CPI time (one CPI per\nprocess, prepare excluded)"),
    ], fontsize=7, loc="upper right")
    b.set_ylim(bottom=0)
    b.set_ylabel("\u00b5s of host time in rearm")
    b.set_title("Re-arm host time")
    handles, _ = b.get_legend_handles_labels()
    handles += [
        matplotlib.lines.Line2D([], [], color=INK2, linestyle="none", marker="v", markersize=4,
                                label="median, same code"),
        matplotlib.lines.Line2D([], [], color=INK2, linestyle="none", marker="^", markersize=4,
                                label="median, new code"),
    ]
    b.legend(handles=handles, fontsize=6.5, loc="upper left", ncol=2)
    b.set_ylim(top=max(b.get_ylim()[1], 1.0) * 1.35)
    fig.text(0.01, -0.06,
             "Color: clutter; solid: 10 targets, dashed: 100 targets. With 100k patches the 10- "
             "and 100-target lines overlap on the left. Right: line and bar are the median and\n"
             "p90 of all re-arms. Swerling-1 targets, Barker-13 at 25 ns (1601 samples), blocks "
             "of 64, PRF 2 kHz; median of 3 processes of 50 timed dwells.",
             fontsize=7.5, color=INK2)
    fig.tight_layout()
    return save(fig, path)


def closed_loop_rows(rows):
    """Table rows: one per closed-loop point, clutter then targets then CPI length."""
    table_rows = []
    for (cpi, targets, patches), row in sorted(rows.items(),
                                               key=lambda kv: (kv[0][2], kv[0][1], kv[0][0])):
        m = row["median"]
        opened = row.get("open_loop")

        def factor(value):
            text = f"{value:.1f}x" if value >= 10 else f"{value:.2f}x"
            return f"<b>{text}</b>" if value >= 1 else text

        table_rows.append([
            f"{cpi:,}", str(targets), fmt_count(patches) if patches else "none",
            f"{m['rearm_same_code_median_s'] * 1e6:.1f} / {m['rearm_chips_median_s'] * 1e6:.1f}",
            f"{m['rearm_p90_s'] * 1e6:.0f} / {row['rearm_max_all_s'] * 1e6:.0f}",
            f"{fmt_ms(m['dwell_median_s'] * 1e3)} / {fmt_ms(m['dwell_p90_s'] * 1e3)}",
            f"{m['dwell_rate_hz']:,.{1 if m['dwell_rate_hz'] < 100 else 0}f}",
            factor(row["real_time_factor"]),
            fmt_ms(opened["cpi_gpu_s"] * 1e3) if opened else "-",
            f"{factor(opened['real_time_factor'])} ({factor(opened['steady_real_time_factor'])})"
            if opened else "-",
        ])
    return table_rows


def cpi_rows(rows):
    """Table rows: one per CPI point, clutter then block size then CPI length."""
    table_rows = []
    for (cpi, block, patches), row in sorted(rows.items(), key=lambda kv: (kv[0][2], kv[0][1],
                                                                            kv[0][0])):
        m = row["median"]

        def factor(value):
            return f"<b>{value:.1f}x</b>" if value >= 1 else f"{value:.2f}x"

        delay = (f"{m['map_delay_s'] * 1e3:.2f} ({row['map_delay_min_s'] * 1e3:.2f}-"
                 f"{row['map_delay_max_s'] * 1e3:.2f})")
        # A two-block CPI has no middle block: the simulation-only run's excess stands in.
        star = "*" if row["first_block_excess_from"] == "simulation" else ""
        # Shares below about 0.5% are differences of medians across processes: not resolved.
        processing = row["processing_share"] * 100
        table_rows.append([
            f"{cpi:,}", str(block), fmt_count(patches) if patches else "none",
            fmt_ms(m["cpi_gpu_s"] * 1e3), delay, f"{m['first_block_excess_s'] * 1e3:.2f}{star}",
            f"{processing:.1f}%" if processing >= 0.5 else "&lt;0.5%",
            factor(row["real_time_factor"]), factor(row["steady_real_time_factor"]),
        ])
    return table_rows


def fig_rdm(npz, path):
    """One range-Doppler map, range bins max-pooled for display, in dB above the noise floor."""
    z = np.load(npz)
    meta = json.loads(str(z["meta"]))
    db = z["rdmap_db"].astype(np.float64)
    r = z["range_m"] / 1e3
    v = z["velocity_mps"]
    order = np.argsort(v)
    db, v = db[order], v[order]
    # A target is one 3.75 m range bin of ~1600; keep the strongest bin of each display row.
    pool = max(1, int(math.ceil(db.shape[1] / 300)))
    rows = db.shape[1] // pool
    db = db[:, : rows * pool].reshape(db.shape[0], rows, pool).max(axis=2)
    floor = np.median(db)
    # Doppler on x, range on y.
    fig, ax = plt.subplots(figsize=(3.6, 3.1))
    ax.grid(False)
    extent = [v[0], v[-1], r[0], r[rows * pool - 1]]
    im = ax.imshow((db - floor).T, origin="lower", aspect="auto", extent=extent, cmap=RDM_RAMP,
                   vmin=0, vmax=60, interpolation="nearest")
    vmax = PRF_HZ * 299792458.0 / meta["carrier_hz"] / 4
    alias = (z["truth_radial_mps"] + vmax) % (2 * vmax) - vmax
    ax.scatter(alias, z["truth_range_m"] / 1e3, s=34, facecolors="none", edgecolors=SERIES[1],
               linewidths=0.7, alpha=0.9)
    ax.set_xlabel("radial velocity (m/s)")
    ax.set_ylabel("range (km)")
    ax.set_title(meta["caption"], fontsize=8.5)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label("dB above noise", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    return save(fig, path)


# ------------------------------------------------------------------------- report
def img(path, width_in):
    """A figure at width_in inches, keeping its aspect ratio."""
    from reportlab.lib.utils import ImageReader

    w, h = ImageReader(str(path)).getSize()
    return Image(str(path), width=width_in * inch, height=width_in * inch * h / w)


def realtime_limit(results, pulses=64):
    """Patches per pulse where a dwell takes its radar time, interpolated linearly in time."""
    points = [(n, ms(results, pulses=pulses, patches=n))
              for n in (10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000)]
    points = [(n, t) for n, t in points if t]
    target = pulses / PRF_HZ * 1e3
    for (n0, t0), (n1, t1) in zip(points, points[1:]):
        if t0 <= target < t1:
            return n0 + (target - t0) * (n1 - n0) / (t1 - t0)
    return float("nan")


def styles():
    s = getSampleStyleSheet()
    base = ParagraphStyle("base", parent=s["Normal"], fontName="Helvetica", fontSize=9.5,
                          leading=13, textColor=colors.HexColor(INK), alignment=TA_LEFT)
    return {
        "title": ParagraphStyle("t", parent=base, fontName="Helvetica-Bold", fontSize=20,
                                leading=24, spaceAfter=4),
        "subtitle": ParagraphStyle("st", parent=base, fontSize=10.5, textColor=colors.HexColor(INK2),
                                   spaceAfter=10),
        "h1": ParagraphStyle("h1", parent=base, fontName="Helvetica-Bold", fontSize=13.5,
                             leading=17, spaceBefore=6, spaceAfter=6),
        "h2": ParagraphStyle("h2", parent=base, fontName="Helvetica-Bold", fontSize=10.5,
                             leading=14, spaceBefore=4, spaceAfter=3),
        "body": base,
        "small": ParagraphStyle("sm", parent=base, fontSize=8, leading=10.5,
                                textColor=colors.HexColor(INK2)),
        "bullet": ParagraphStyle("b", parent=base, leftIndent=12, bulletIndent=2, spaceAfter=2),
        "tile_value": ParagraphStyle("tv", parent=base, fontName="Helvetica-Bold", fontSize=19,
                                     leading=22, textColor=colors.HexColor(INK)),
        "tile_label": ParagraphStyle("tl", parent=base, fontSize=8, leading=10,
                                     textColor=colors.HexColor(INK2)),
    }


def tiles(st, items):
    cells = [[Paragraph(v, st["tile_value"]) for v, _ in items],
             [Paragraph(label, st["tile_label"]) for _, label in items]]
    t = Table(cells, colWidths=[1.82 * inch] * len(items))
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f3f2ef")),
        ("LINEBEFORE", (1, 0), (-1, -1), 4, colors.white),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, 0), 9), ("BOTTOMPADDING", (0, -1), (-1, -1), 9),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
    ]))
    return t


def table(st, header, rows, widths):
    data = [[Paragraph(f"<b>{h}</b>", st["small"]) for h in header]]
    data += [[Paragraph(str(c), st["small"]) for c in row] for row in rows]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(INK2)),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(GRID)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    return t


def one_second_rows(results):
    """Representative dwells: time, dwells and pulses per second, IQ rate, real-time factor."""
    cases = [
        ("64 pulses, 10 targets, no clutter", dict(patches=0)),
        ("64 pulses, 100 targets, no clutter", dict(targets=100, patches=0)),
        ("64 pulses, 100 targets, 10k patches", dict(targets=100, patches=10_000)),
        ("64 pulses, 10 targets, 100k patches", dict()),
        ("64 pulses, 100 targets, 100k patches", dict(targets=100)),
        ("64 pulses, 10 targets, 300k patches", dict(patches=300_000)),
        ("16 pulses, 100 targets, 1M patches", dict(pulses=16, targets=100, patches=1_000_000)),
        ("64 pulses, 10 targets, 1M patches", dict(patches=1_000_000)),
        ("256 pulses, 100 targets, 100k patches", dict(pulses=256, targets=100)),
        ("256 pulses, 100 targets, 1M patches", dict(pulses=256, targets=100, patches=1_000_000)),
        ("256 pulses, 10 ns chips, 100 targets, 1M", dict(pulses=256, chip=10, targets=100,
                                                         patches=1_000_000)),
    ]
    rows = []
    for label, kw in cases:
        pulses = kw.get("pulses", 64)
        k = (pulses, kw.get("chip", 25), kw.get("targets", 10), kw.get("patches", 100_000),
             "barker13", 13, 1, False)
        row = results.get(k)
        if row is None:
            continue
        t = row["steady_median_s"] * 1e3
        rate = row["iq_bytes_per_dwell"] / (t * 1e-3) / 1e9
        rt = realtime(pulses, t)
        rows.append([label, fmt_ms(t), f"{1e3 / t:,.0f}", f"{pulses * 1e3 / t:,.0f}",
                     f"{rate:.2f}", f"<b>{rt:.1f}x</b>" if rt >= 1 else f"{rt:.2f}x"])
    return rows


def closed_loop_page(st, rows, figs, run):
    """The closed-loop page: method, figure, table and notes; nothing without rows."""
    if not rows:
        return []
    medians = [r["median"] for r in rows.values()]
    same = [m["rearm_same_code_median_s"] * 1e6 for m in medians]
    new = [m["rearm_chips_median_s"] * 1e6 for m in medians]
    peak = max(r["rearm_max_all_s"] for r in rows.values()) * 1e6
    first = [m["first_dwell_excess_s"] * 1e3 for m in medians if "first_dwell_excess_s" in m]
    warm = [m["excess_median_s"] * 1e3 for m in medians if "excess_median_s" in m]
    opened = [(r["median"]["dwell_median_s"], r["open_loop"])
              for r in rows.values() if r.get("open_loop")]
    story = [
        PageBreak(),
        Paragraph("Closed-loop dwells", st["h1"]),
        Paragraph(
            "One prepared Session runs dwell after dwell, with no new prepare. Before each "
            "dwell the bench calls <i>rearm</i> with the next start time (back to back), the "
            "targets moved on the host (constant velocity to the new start, plus a small "
            "random step) and, every other dwell, a new 13-chip code (P4 and Barker-13 in "
            "turn). It then pushes the CPI's blocks of 64 pulses and pulls the map from the "
            "last one, leased and copied on the device, as on the previous page. No file "
            "writers. The dwell time runs from the re-arm call to the map being ready (GPU "
            "clock, through an event on the idle consumer stream); the dwell rate counts whole "
            "dwells per second of host wall time, including waiting for the map copy and "
            "moving the targets. Real time is the CPI duration (P<sub>cpi</sub> / 2 kHz) over "
            "the median dwell time. The open-loop figures are the same CPI timed once per "
            "process (first push to map, prepare excluded); in brackets, its steady real-time "
            "factor leaves out the first block's cold start. 5 warm-up dwells, then 50 timed "
            "dwells; median of 3 processes.", st["body"]),
        Spacer(1, 6),
        img(fig_closed_loop(rows, figs / "closed-loop.png"), 7.2),
        Spacer(1, 6),
        table(st, ["pulses / CPI", "targets", "clutter",
                   "re-arm (\u00b5s) median: same / new code", "re-arm (\u00b5s) p90 / max",
                   "dwell (ms) median / p90", "dwells/s", "real time", "open loop (ms)",
                   "open-loop real time (steady)"],
              closed_loop_rows(rows),
              [0.62 * inch, 0.6 * inch, 0.56 * inch, 0.98 * inch, 0.72 * inch, 0.88 * inch,
               0.6 * inch, 0.58 * inch, 0.6 * inch, 1.06 * inch]),
        Spacer(1, 4),
    ]
    notes = [f"Re-arm takes {min(same):.0f} to {max(same):.0f} \u00b5s of host time when the "
             f"code is kept and {min(new):.0f} to {max(new):.0f} \u00b5s when it is replaced "
             f"(medians per point; at most {peak:.0f} \u00b5s), against the 1 ms aim."]
    if opened:
        ratios = [o["cpi_gpu_s"] / c for c, o in opened]
        notes.append(f"One CPI per process takes {min(ratios):.2f} to {max(ratios):.2f} times as "
                     "long as a re-armed dwell, re-arm included. Most of that gain is the first "
                     "block's cold start, which a warm process no longer pays: against the "
                     "open-loop steady real-time factor the closed loop is within a few percent.")
    if first and warm:
        notes.append(f"The process's first dwell pays a first-block cold start of "
                     f"{min(first):.2f} to {max(first):.2f} ms; re-armed dwells are warm (first-"
                     f"block excess {min(warm) * 1e3:+.0f} to {max(warm) * 1e3:+.0f} \u00b5s).")
    story.append(Paragraph(" ".join(notes) + f" Run: {run}.", st["small"]))
    return story


def build(args):
    results = load_runs(args.timing)
    before = load_runs([args.before]) if args.before else None
    middle = load_runs([args.middle]) if args.middle else None
    figs = OUTPUT / args.rdm / "report-figures"
    figs.mkdir(parents=True, exist_ok=True)
    st = styles()
    story = []

    base = ms(results)
    floor = ms(results, patches=0)
    limit = realtime_limit(results)
    rate_100k = 100_000 * 64 / (base * 1e-3) / 1e9
    rate_1m = 1_000_000 * 64 / (ms(results, patches=1_000_000) * 1e-3) / 1e9
    largest = ms(results, pulses=256, chip=10, targets=100, patches=1_000_000)
    patch_pulse_ns = ((ms(results, patches=1_000_000) - ms(results, patches=300_000)) * 1e6
                      / (700_000 * 64))
    story += [
        Paragraph("Pulse-Doppler simulation: how much fits in one second", st["title"]),
        Paragraph("Time-domain PD dwells with phase-coded pulses, Swerling point targets and "
                  "statistical land clutter, raw IQ handed to an in-process consumer. One H100 "
                  "NVL, steady state, " + args.date + ".", st["subtitle"]),
        tiles(st, [
            (f"{base:.1f} ms", "per 64-pulse dwell with 10 targets and 100k clutter patches"),
            (f"{realtime(64, base):.1f}x", "faster than real time at that point (2 kHz PRF)"),
            (f"~{limit / 1e3:.0f}k", "clutter patches per pulse at the real-time limit"),
            (f"{rate_1m:.1f} G", "clutter patch-pulses per second at 1M patches"),
        ]),
        Spacer(1, 8),
        Paragraph("Headlines", st["h1"]),
    ]
    bullets = [
        f"<b>Real time up to about {limit / 1e3:.0f}k clutter patches per pulse.</b> Below that the "
        "GPU simulates a dwell faster than the radar transmits it, whatever the dwell length: 16, 64 "
        "and 256 pulses cross 1x at the same patch count, because the cost is per pulse.",
        f"<b>In one second</b> the GPU synthesizes {rate_100k:.1f} to {rate_1m:.1f} billion clutter "
        f"patch-pulses: 100k patches for {64e3 / base:,.0f} pulses ({1e3 / base:.0f} dwells of 64), or "
        f"1M patches for {64e3 / ms(results, patches=1_000_000):,.0f} pulses. Without clutter it "
        f"runs {1e3 / floor:,.0f} 64-pulse dwells per second. Every dwell measured finishes well "
        f"under one second; the largest, 256 pulses x 1M patches at 10 ns chips, takes "
        f"{largest / 1e3:.2f} s.",
        "<b>Chip size is nearly free when clutter dominates.</b> Going from 200 ns to 10 ns "
        "chips (20x the samples and IQ bytes) costs 1.0 to 1.4x with 100k or more patches, "
        "because synthesis forms each echo by sample recurrence. In target-only dwells, which "
        "are now very short, the samples show more (up to 5x). Code length matters: a "
        "1024-chip P4 code costs about 4.6x a Barker-13.",
        f"<b>Point targets are cheap now.</b> With motion and RCS evaluated on the GPU, 1,000 "
        f"targets x 256 pulses take {ms(results, pulses=256, targets=1000, patches=0):.1f} ms "
        f"(134 ms originally), and 100 targets add about "
        f"{ms(results, targets=100, patches=0) - ms(results, targets=10, patches=0):.2f} ms to a "
        "64-pulse dwell. Details on the point-target page.",
    ]
    story += [Paragraph(b, st["bullet"], bulletText="\u2022") for b in bullets]
    story += [
        Spacer(1, 8),
        Paragraph("When is it real time?", st["h1"]),
        img(fig_realtime(results, figs / "realtime.png"), 7.2),
        Paragraph("Shaded: faster than the radar. Left: 64-pulse dwells against clutter, 10 targets. "
                  "Right: 100 targets, 16, 64 and 256 pulses per dwell; the real-time limit does "
                  "not depend on dwell length.", st["small"]),
        PageBreak(),
        Paragraph("What fits in one second", st["h1"]),
        table(st, ["Dwell (25 ns Barker-13 unless noted)", "ms / dwell", "dwells / s", "pulses / s",
                   "IQ GB/s", "real time"],
              one_second_rows(results),
              [2.75 * inch, 0.8 * inch, 0.8 * inch, 0.85 * inch, 0.7 * inch, 0.8 * inch]),
        Paragraph("IQ GB/s is the uncompressed complex64 IQ delivered to the consumer per second. "
                  "Bold real-time factors meet real time.", st["small"]),
        Spacer(1, 10),
        Paragraph("What is timed", st["h2"]),
        Paragraph(
            "Each point runs 12 dwells back to back through a Session (schedule, scatter, "
            "synthesize, receive). For every dwell the uncompressed IQ ([channel, window, sample] "
            "complex64 on the device) is copied on the GPU into a consumer's buffer on its own "
            "stream, and the time between consecutive copies completing is the dwell time (median "
            "after two warm-up dwells). Excluded: plug-in load, configuration, the 0.2 to 0.6 s "
            "prepare, and writing anything to disk, including range-Doppler maps. Real-time factor = "
            "radar dwell time (pulses / 2 kHz) / simulated dwell time.", st["body"]),
        Spacer(1, 4),
        Paragraph(
            "Scenario: X band (9.5 GHz), 20 m mast, PRF 2 kHz, receive window 0 to 40 us (6 km), "
            "one sample per chip. Barker-13 by default. Swerling-1, 10 m<super>2</super> targets over "
            "a 90 degree sector; K-distributed land clutter (nu = 1, 10 m/s wind, gamma = -20 dB) on "
            "the same sector from 0.5 to 5.8 km, patch spacing set by the requested patch count.",
            st["body"]),
        PageBreak(),
        Paragraph("What the cost depends on", st["h1"]),
    ]
    heat = fig_chip_heatmap(results, figs / "chips.png")
    story += [
        Table([[img(heat, 3.6),
                Paragraph(
                    "<b>Chip size barely matters.</b> Each row has 20x fewer samples per pulse than "
                    "the one above it at the top end (4001 samples at 10 ns, 201 at 200 ns), yet the "
                    "dwell time changes by at most 1.4x. Synthesis forms each scatterer's echo by a "
                    "sample recurrence instead of a per-sample sum, so the cost follows scatterers "
                    "and pulses, not samples.<br/><br/><b>Clutter dominates.</b> Each column is 10x "
                    "the patches; above about 100k patches the time grows in proportion, at about "
                    f"{patch_pulse_ns:.2f} ns per patch per pulse.", st["body"])]],
              colWidths=[3.75 * inch, 3.45 * inch],
              style=[("VALIGN", (0, 0), (-1, -1), "MIDDLE")]),
        Spacer(1, 8),
        img(fig_scaling(results, figs / "scaling.png"), 7.2),
        Spacer(1, 6),
        Paragraph("Two dwells in flight or CUDA graphs gave no gain: the GPU is already fully busy.",
                  st["small"]),
        PageBreak(),
        Paragraph("Point targets", st["h1"]),
    ]
    target_fig = fig_targets(results, before, figs / "targets.png", middle)
    per_target_ns = ((ms(results, pulses=256, targets=1000, patches=0) -
                      ms(results, pulses=256, targets=10, patches=0)) * 1e6 / (256 * 990))
    if before and middle:
        text = (
            "<b>Original:</b> each pulse launched one 64-thread kernel per 64 targets (about 15 us "
            "each), and a host check of every target against every receive window grew as "
            "pulses<super>2</super> x targets.<br/><br/>"
            "<b>Launch fix:</b> carrier rows copied in a few transfers per dwell, an exact "
            "bounding-sphere leg test and batched schedule writes; bit-identical output. The host "
            "still evaluated every target's motion and Swerling draw at every pulse.<br/><br/>"
            "<b>Now:</b> the scene evaluates every target at every pulse on the GPU (bit-identical "
            "to its host snapshot), the RCS model draws on the GPU (within 2 ulp of the host) and "
            "one kernel checks and writes the carriers. Targets cost about "
            f"{per_target_ns:.0f} ns per target per pulse.")
    elif before:
        text = (
            "Before the fix each pulse launched one 64-thread kernel per 64 targets (about 15 us "
            "each), and a host check of every target against every receive window grew as "
            "pulses<super>2</super> x targets. The fix copies whole runs of carrier rows in a few "
            "transfers per dwell, replaces the all-pairs check with an exact bounding-sphere test, "
            "and batches the schedule stage's per-pulse writes. Output is bit-identical.")
    else:
        text = (
            "Targets-only dwells cost about 0.26 us per target per pulse, plus a term in "
            "pulses<super>2</super> x targets: one 64-thread kernel per 64 targets per pulse and a "
            "host check against every receive window.")
    story += [
        Table([[img(target_fig, 3.7),
                Paragraph(text, st["body"])]],
              colWidths=[3.85 * inch, 3.35 * inch], style=[("VALIGN", (0, 0), (-1, -1), "MIDDLE")]),
        Spacer(1, 8),
    ]
    rows = []
    for pulses in (16, 64, 256):
        for t in (10, 100, 1000):
            now = ms(results, pulses=pulses, targets=t, patches=0)
            if now is None:
                continue
            old = ms(before, pulses=pulses, targets=t, patches=0) if before else None
            mid = ms(middle, pulses=pulses, targets=t, patches=0) if middle else None
            rows.append([pulses, t, fmt_ms(old), fmt_ms(mid), fmt_ms(now),
                         f"{old / now:.1f}x" if old else "-", f"{realtime(pulses, now):.1f}x"])
    story.append(table(st, ["pulses", "targets", "original (ms)", "launch fix (ms)", "now (ms)",
                            "speedup", "real time now"], rows,
                       [0.65 * inch, 0.7 * inch, 1.05 * inch, 1.1 * inch, 0.9 * inch, 0.8 * inch,
                        1.0 * inch]))
    if args.cpi:
        cpi = load_cpi(args.cpi)
        story += [
            PageBreak(),
            Paragraph("One CPI, one map", st["h1"]),
            Paragraph(
                "A CPI longer than a block: the timeline is one CPI, synthesized in blocks of 64 "
                "or 512 pulses. Each block's pulses are compressed as they arrive; the block that "
                "ends the CPI runs the Doppler FFT and CFAR and publishes the one map, which the "
                "consumer leases from the Session and copies on the device. No file writers. "
                "CPI time runs from the first push to the map being ready, every block "
                "included. The Session hands out a block only after all of its stages finish, "
                "so 'ready' is when the host observes that completion, read on the GPU clock "
                "(the host wall clock agrees by construction). Synthesis is the same CPI run "
                "without processing; processing is the rest, and shares below about 0.5% are "
                "not resolved. The map delay (median, min-max of 3 repeats) is the CPI's last "
                "block less that block in the simulation-only run: the Doppler FFT, CFAR and "
                "the last block's compression. The first block pays a cold start (first-block "
                "excess: its time less the median of the later blocks); the steady real-time "
                "factor leaves it out.", st["body"]),
            Spacer(1, 6),
            img(fig_cpi(cpi, figs / "cpi.png"), 7.2),
            Spacer(1, 6),
            table(st, ["pulses / CPI", "block", "clutter", "CPI (ms)", "map delay (ms)",
                       "first-block excess (ms)", "processing", "real time", "steady real time"],
                  cpi_rows(cpi),
                  [0.8 * inch, 0.5 * inch, 0.55 * inch, 0.65 * inch, 1.25 * inch, 0.9 * inch,
                   0.85 * inch, 0.75 * inch, 0.85 * inch]),
            Paragraph("* Two-block CPI: the first-block excess comes from the simulation-only "
                      "run, so it misses any cold start in processing.", st["small"]),
        ]
    if args.closed_loop:
        loop = load_closed_loop(args.closed_loop)
        story += closed_loop_page(st, loop, figs, args.closed_loop)
    story += [PageBreak(), Paragraph("Example range-Doppler maps", st["h1"]),
              Paragraph(
                  "One dwell of the same scenarios through the full PD chain on the GPU: pulse "
                  "compression, Doppler FFT (Hamming) and CFAR. Shown is the pipeline's own "
                  "range-Doppler map in dB above its noise floor, with each display row the "
                  "strongest of its range bins (a target fills one 3.75 m bin of about 1,600). "
                  "Orange circles mark where each target's "
                  "range and radial velocity (aliased into +/-15.8 m/s at 2 kHz PRF) put it. The "
                  "clutter ridge sits at zero Doppler, spread by the 10 m/s wind. Positive velocity "
                  "is receding. Swerling-1 targets fade in and out from dwell to dwell.", st["body"]),
              Spacer(1, 6)]
    names = ["t10-k0", "t100-k0", "t100-k10k", "t100-k100k", "t100-k1m", "p256-t100-k100k",
             "c10ns-t100-k100k", "p4x256-t100-k100k"]
    images = [img(fig_rdm(OUTPUT / args.rdm / f"{n}.npz", figs / f"rdm-{n}.png"), 3.55)
              for n in names
              if (OUTPUT / args.rdm / f"{n}.npz").exists()]
    pairs = [images[i:i + 2] for i in range(0, len(images), 2)]
    for i, pair in enumerate(pairs):
        story.append(Table([pair], colWidths=[3.62 * inch, 3.62 * inch]))
        story.append(Spacer(1, 4))
    story += [
        Spacer(1, 6),
        Paragraph("Reproducing", st["h2"]),
        Paragraph(
            "examples/simulation/pipelines/dwell-timing: sweep.py (timing, through bench/dwell_bench), "
            "rdm_gallery.py (maps, through curf-run) and make_report.py (this document). Timing "
            f"runs: {', '.join(args.timing)}" + (f"; original: {args.before}" if args.before else "")
            + (f"; launch fix: {args.middle}" if args.middle else "")
            + (f"; CPI: {args.cpi}" if args.cpi else "")
            + (f"; closed loop: {args.closed_loop}" if args.closed_loop else "")
            + f". Maps: {args.rdm}.",
            st["small"]),
    ]

    def frame(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor(MUTED))
        canvas.drawString(0.7 * inch, 0.45 * inch, "cuRF dwell-timing study")
        canvas.drawRightString(letter[0] - 0.7 * inch, 0.45 * inch, f"{doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(args.out), pagesize=letter, leftMargin=0.65 * inch,
                            rightMargin=0.65 * inch, topMargin=0.6 * inch, bottomMargin=0.7 * inch,
                            title="Pulse-Doppler simulation timing", author="cuRF")
    doc.build(story, onFirstPage=frame, onLaterPages=frame)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timing", action="append", required=True)
    parser.add_argument("--before", default=None)
    parser.add_argument("--middle", default=None,
                        help="run after the launch fix, before the device evaluation")
    parser.add_argument("--cpi", default=None, help="CPI sweep run (sweep.py --plan cpi)")
    parser.add_argument("--closed-loop", default=None,
                        help="closed-loop sweep run (sweep.py --plan closed-loop)")
    parser.add_argument("--rdm", required=True)
    parser.add_argument("--date", default="2026-11-06")
    parser.add_argument("--out", type=Path, required=True)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
