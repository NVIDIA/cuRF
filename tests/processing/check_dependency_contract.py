# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check active MatX package feature settings, including negative configurations."""

import argparse
import subprocess
import tempfile
from pathlib import Path


def main():
    """Vary features on real dependency targets without substituting their headers."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "cmake",
        "module-dir",
        "work-root",
        "cxx",
        "cuda-root",
        "matx-package",
        "cccl-package",
        "generator",
    ):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--prefix-path", default="")
    args = parser.parse_args()
    package = Path(args.matx_package)
    config = next(
        path
        for path in package.iterdir()
        if path.name.lower() in {"matxconfig.cmake", "matx-config.cmake"}
    )
    version = next(
        path
        for path in package.iterdir()
        if path.name.lower() in {"matxconfigversion.cmake", "matx-config-version.cmake"}
    )
    root = Path(args.work_root)
    root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="cub-cache-", dir=root))
    source = work / "source"
    source.mkdir()
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.30)\n"
        "project(DependencyContract LANGUAGES CXX)\n"
        "find_package(CUDAToolkit 13.0 REQUIRED)\n"
        "find_package(CCCL 3.3.4 EXACT REQUIRED CONFIG)\n"
        "find_package(MatX 1.1.0 EXACT REQUIRED CONFIG)\n"
        'include("${CURF_TEST_MODULE_DIR}/cuRFDependencies.cmake")\n'
        "curf_validate_cccl_headers()\n"
    )
    for name, enabled, index32, diagnostic in (
        ("enabled", True, False, ""),
        ("missing", False, False, "requires MATX_DISABLE_CUB_CACHE"),
        ("index32", True, True, "requires 64-bit MatX indices"),
    ):
        wrapper = work / f"matx-{name}"
        wrapper.mkdir()
        # Forward to the actual package and headers. Only its feature definitions change;
        # version, include order and all transitive dependencies are preserved.
        (wrapper / "MatXConfig.cmake").write_text(
            f"include([==[{config}]==])\n"
            "get_target_property(definitions matx::matx INTERFACE_COMPILE_DEFINITIONS)\n"
            'list(FILTER definitions EXCLUDE REGEX "^MATX_DISABLE_CUB_CACHE($|=)")\n'
            + ("list(APPEND definitions MATX_DISABLE_CUB_CACHE)\n" if enabled else "")
            + ("list(APPEND definitions MATX_INDEX_32_BIT)\n" if index32 else "")
            + "set_property(TARGET matx::matx PROPERTY INTERFACE_COMPILE_DEFINITIONS "
            '"${definitions}")\n'
        )
        (wrapper / "MatXConfigVersion.cmake").write_text(f"include([==[{version}]==])\n")
        build = work / f"build-{name}"
        result = subprocess.run(
            [
                args.cmake,
                "-S",
                str(source),
                "-B",
                str(build),
                "-G",
                args.generator,
                f"-DCMAKE_CXX_COMPILER={args.cxx}",
                f"-DCMAKE_PREFIX_PATH={args.prefix_path}",
                f"-DCUDAToolkit_ROOT={args.cuda_root}",
                f"-DMatX_DIR={wrapper}",
                f"-DCCCL_DIR={args.cccl_package}",
                f"-DCURF_TEST_MODULE_DIR={args.module_dir}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        output = result.stdout + result.stderr
        (work / f"{name}.log").write_text(output)
        if not diagnostic and result.returncode:
            raise RuntimeError(f"Qualified MatX package rejected; see {work / f'{name}.log'}")
        if diagnostic:
            if result.returncode == 0:
                raise RuntimeError(f"Unqualified MatX package {name} accepted; see {work}")
            probe = build / "cuRFCCCLHeaders.log"
            if not probe.is_file() or diagnostic not in probe.read_text():
                raise RuntimeError(f"MatX package rejected for an unrelated reason; see {work}")
        print(f"MatX features {name}: {'rejected' if diagnostic else 'accepted'} as required")


if __name__ == "__main__":
    main()
