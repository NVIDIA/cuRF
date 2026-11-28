# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prevent duplicate window formulas and compact FFT planners in native DSP adapters."""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source_rules"))
from check_model_casts import strip_comments_and_strings  # noqa: E402

COMPACT_FFT_OWNER = "src/signal/fft/compact_fft.cu"
SAR_IMAGE_STAGE = "src/simulator/plugins/simulation/sar/image_stage.cu"

REQUIRED_SOURCES = (
    COMPACT_FFT_OWNER,
    SAR_IMAGE_STAGE,
    "src/signal/fft/fft_plan.cu",
    "src/signal/detail/curf_internal/range_compression_kernels.cuh",
    "src/signal/conditioning/clutter.cu",
    "src/simulator/plugins/dsp_mti/src/stage_mti.cpp",
    "src/signal/detail/curf_internal/spectrum_output.cuh",
    "src/signal/detail/curf_internal/spectrum_pack.cuh",
    "src/signal/detail/curf_internal/receive_power.cuh",
    "src/signal/fmcw/kernels.cu",
    "src/signal/sar/two_leg/image.cu",
    "src/signal/sar/two_leg/backprojection.cuh",
    "src/signal/sar/acquisition/td_transform_kernels.cuh",
    "src/signal/window/taper.cpp",
    "include/curf/coordinates/math.hpp",
    "src/signal/sar/two_leg/plan.hpp",
    "src/simulator/plugins/receiver_hw/src/filter.cu",
    "src/simulator/plugins/simulation/sar/td_transform.cu",
    "src/simulator/plugins/simulation/sar/collection.hpp",
    "src/simulation/receiver_hw/src/filter_design.cpp",
    "src/signal/spatial/beamforming.cu",
    "src/simulator/plugins/dsp_beamforming/src/stage_beamforming.cu",
    "src/signal/detail/curf_internal/dsp_export.hpp",
    "src/signal/detection/cfar.cu",
    "src/signal/detection/cfar_internal.hpp",
    "src/signal/detection/grouping.cu",
    "src/signal/fmcw/fmcw_fft.cu",
    "src/signal/fmcw/fmcw_fft.hpp",
    "src/signal/fmcw/kernels.hpp",
    "src/signal/fmcw/privatekernels.cuh",
    "src/signal/detail/curf_internal/prepared_fft.hpp",
    "src/signal/pulse_doppler/correlation.cuh",
    "src/signal/pulse_doppler/pc.cu",
    "src/signal/pulse_doppler/pc_rd.hpp",
    "src/signal/pulse_doppler/pc_rd_internal.hpp",
    "src/signal/pulse_doppler/pc_rd_taper.hpp",
    "src/signal/pulse_doppler/rd.cu",
    "src/signal/sar/two_leg/image.hpp",
)


def violations(relative, text):
    """Report numerical implementations that belong to the canonical processing owner."""
    source = strip_comments_and_strings(text)
    errors = []
    native_dsp = relative.startswith("src/signal/fmcw/") or (
        relative
        in (
            "src/signal/detection/cfar.cu",
            "src/signal/detection/cfar_internal.hpp",
            "src/signal/pulse_doppler/pc.cu",
            "src/signal/pulse_doppler/rd.cu",
            "src/signal/pulse_doppler/pc_rd_internal.hpp",
        )
    )
    if native_dsp and re.search(
        r"^\s*#\s*include\s*<\s*(?:matx\.h|curf/(?:core|interop)/matx\.hpp"
        r"|cublas(?:_v2|Lt)?\.h)\s*>",
        source,
        re.MULTILINE,
    ):
        errors.append(f"{relative}: native DSP must use its checked CUDA dependencies")
    if re.search(r"\b(?:WindowFamily|window_value)\b", source):
        errors.append(f"{relative}: obsolete coordinate window API")
    # Only the shared canonical planner may describe compact cuFFT plans.
    if relative != COMPACT_FFT_OWNER and re.search(
        r"\b(?:cufft(?:MakePlan1d|MakePlanMany|Plan1d|PlanMany|XtMakePlanMany|XtGetSizeMany))\s*\(",
        source,
    ):
        errors.append(f"{relative}: compact planning must use plan_compact_fft")
    if relative == "src/signal/window/taper.cpp" and re.search(
        r"\b(?:cos|sin|acosh|cyl_bessel_i)\s*\(", source
    ):
        errors.append(f"{relative}: window formula belongs in signal/window")
    if re.search(r"__global__\s+void\s+\w*hamming\w*\s*\(", source, re.IGNORECASE):
        errors.append(f"{relative}: duplicate Hamming generator")
    if relative.startswith("src/signal/fmcw/") and re.search(
        r"__global__\s+void\s+(?:ortho_divide|shift_rows|pack_window|pack_callable_arrays|"
        r"pack_callable_products|pack_range_array|sum4|sum_generic|receive_sum(?:_four)?)\s*\(",
        source,
    ):
        errors.append(
            f"{relative}: spectrum packing, output and receive reductions have shared owners"
        )
    if (
        relative
        in (
            "src/signal/fft/fft_plan.cu",
            "src/signal/sar/two_leg/plan.hpp",
            "src/simulator/plugins/receiver_hw/src/filter.cu",
            "src/simulator/plugins/simulation/sar/td_transform.cu",
            SAR_IMAGE_STAGE,
        )
        or relative.startswith(("src/signal/fmcw/", "src/signal/pulse_doppler/"))
    ) and re.search(
        r"\bcufft(?:Create|Destroy|SetAutoAllocation|SetStream|SetWorkArea|XtExec|ExecC2C|ExecZ2Z)\s*\(",
        source,
    ):
        errors.append(f"{relative}: cuFFT plan lifecycle belongs to PreparedFftPlan")
    return errors


def main():
    """Check known adapters and compact native DSP, with planted-violation self checks."""
    probes = [
        (SAR_IMAGE_STAGE, "cufftDestroy(handle);"),
        ("src/signal/fmcw/fmcw_fft.cu", "#include <cublasLt.h>"),
        ("src/signal/fmcw/fmcw_fft.cu", "#include <curf/core/matx.hpp>"),
        ("src/simulator/plugins/receiver_hw/src/filter.cu", "cufftMakePlanMany(x);"),
        ("src/simulator/plugins/receiver_hw/src/filter.cu", "cufftPlan1d(x);"),
        ("src/signal/sar/two_leg/plan.hpp", "cufftPlanMany(x);"),
        ("src/signal/sar/two_leg/plan.hpp", "cufftCreate(x);"),
        ("src/signal/pulse_doppler/pc.cu", "#include <matx.h>"),
        ("src/signal/window/taper.cpp", "auto x = std::cos(theta);"),
        ("native.cu", "__global__ void hamming_window(float* output) {}"),
        ("native.cu", "cufftMakePlan1d(handle, n, type, batch, &size);"),
        ("native.cu", "window_value(family, i, n);"),
        ("src/signal/fmcw/privatekernels.cuh", "__global__ void shift_rows(float* output) {}"),
        ("src/signal/fft/fft_plan.cu", "cufftDestroy(handle);"),
        ("src/signal/pulse_doppler/pc.cu", "cufftExecZ2Z(handle, in, out, CUFFT_FORWARD);"),
    ]
    for path, text in probes:
        if not violations(path, text):
            raise RuntimeError(f"ownership checker missed planted violation: {text}")
    if violations("native.cu", '// cufftMakePlan1d(x);\nauto s = "window_value(x)";'):
        raise RuntimeError("ownership checker inspected comments or strings")

    root = Path(sys.argv[1])
    paths = [root / relative for relative in REQUIRED_SOURCES]
    missing = [str(path.relative_to(root)) for path in paths if not path.is_file()]
    if missing:
        print("missing ownership scan inputs: " + ", ".join(missing), file=sys.stderr)
        return 1
    # Required files detect missing owners; discovery also covers future helpers.
    paths = sorted(
        set(paths)
        | {
            path
            for path in (root / "src/signal").rglob("*")
            if path.is_file() and path.suffix in {".c", ".cpp", ".cu", ".h", ".hpp", ".cuh"}
        }
    )
    errors = [
        error
        for path in paths
        for error in violations(path.relative_to(root).as_posix(), path.read_text())
    ]
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("DSP ownership: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
