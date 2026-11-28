# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate SICD against a relocated installed SDK and stock C/C++/CUDA consumers."""

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from sicd_fixture import write_fixture


def verify(args, work):
    """Build and run isolated consumer programs against the relocated package."""
    source = Path(args.source)
    env = os.environ.copy()
    for name in ("CMAKE_PREFIX_PATH", "LD_LIBRARY_PATH", "CPATH", "CPLUS_INCLUDE_PATH"):
        env.pop(name, None)

    def run(*command):
        return subprocess.check_output(command, env=env, text=True)

    original = work / "original"
    prefix = work / "relocated"
    run(args.cmake, "--install", args.build, "--prefix", original)
    original.rename(prefix)
    info = json.loads((prefix / args.datadir / "curf/build-info.json").read_text())
    assert "sicd" in info["capabilities"]
    library = prefix / args.libdir / "libcurf_sicd.so"
    symbols = run("nm", "-D", "--defined-only", "--format=posix", library)
    entries = (source / "cmake/processing/sicd_exports.map").read_text()
    assert {line.split()[0] for line in symbols.splitlines()} == set(
        re.findall(r"^\s*(curf_sicd_\w+);", entries, re.MULTILINE)
    )
    dynamic = run("readelf", "-d", library)
    assert "$ORIGIN" in dynamic
    package = prefix / args.libdir / "cmake/cuRF"
    assert all("tinyxml2" not in item.read_text() for item in package.glob("cuRFTargets*.cmake"))

    probes = work / "probes"
    probes.mkdir()
    for filename in ("test_sicd.c", "test_sicd_device.cpp", "test_sicd_matx.cu"):
        shutil.copyfile(source / "tests/processing" / filename, probes / filename)
    for extension in ("c", "cpp"):
        header = "sicd_metadata.h" if extension == "c" else "sicd_metadata.hpp"
        (probes / f"metadata.{extension}").write_text(
            f"#include <curf/io/{header}>\n"
            "#if defined(DLPACK_DLPACK_H_) || defined(__CUDA_RUNTIME_API_H__)\n"
            '#error "SICD metadata must not include DLPack or CUDA"\n#endif\n'
        )
    (probes / "digest.cpp").write_text(
        '#include <cstring>\n#include "curf/io/sicd_metadata.hpp"\n'
        'extern "C" const char* curf_sicd_contract_digest() { return "wrong"; }\n'
        "int main() {\n"
        "try { curf::io::sicd::detail::check_sicd_contract(); }\n"
        'catch (const std::exception& e) { return std::strstr(e.what(), "SICD") ? 0 : 1; }\n'
        "return 2;\n}\n"
    )
    (probes / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.30.4)\n"
        "project(SicdSdk LANGUAGES C CXX CUDA)\n"
        "set(CMAKE_C_STANDARD 11)\nset(CMAKE_CXX_STANDARD 20)\nset(CMAKE_CUDA_STANDARD 20)\n"
        "set(CMAKE_C_EXTENSIONS OFF)\nset(CMAKE_CXX_EXTENSIONS OFF)\n"
        "find_package(cuRF CONFIG REQUIRED COMPONENTS sicd matx)\n"
        "add_library(metadata OBJECT metadata.c metadata.cpp)\n"
        'target_include_directories(metadata PRIVATE "${INCLUDE_ROOT}")\n'
        "add_executable(host test_sicd.c)\nadd_executable(device test_sicd_device.cpp)\n"
        "add_executable(matx test_sicd_matx.cu)\nadd_executable(digest digest.cpp)\n"
        "target_link_libraries(host PRIVATE cuRF::sicd)\n"
        "target_link_libraries(device PRIVATE cuRF::sicd CUDA::cudart)\n"
        "target_link_libraries(matx PRIVATE cuRF::sicd cuRF::matx)\n"
        "target_link_libraries(digest PRIVATE cuRF::sicd)\n"
    )
    build = work / "build"
    run(
        args.cmake,
        "-S",
        probes,
        "-B",
        build,
        f"-DCMAKE_PREFIX_PATH={prefix}",
        f"-DINCLUDE_ROOT={prefix / 'include'}",
        f"-DMatX_DIR={args.matx_package}",
        f"-DCCCL_DIR={args.cccl_package}",
        f"-DCMAKE_CUDA_ARCHITECTURES={info['configured_cuda_architectures']}",
    )
    run(args.cmake, "--build", build, "--parallel", "2")
    fixture = work / "input.nitf"
    write_fixture(fixture, 64, 128)
    run(build / "host", fixture, work / "host.nitf", "1")
    run(build / "device", fixture, work / "device.nitf")
    run(build / "matx", fixture)
    run(build / "digest")
    example = work / "example"
    run(
        args.cmake,
        "-S",
        prefix / args.datadir / "curf/examples/sicd",
        "-B",
        example,
        f"-DCMAKE_PREFIX_PATH={prefix}",
        "-DCMAKE_DISABLE_FIND_PACKAGE_tinyxml2=ON",
    )
    run(args.cmake, "--build", example)
    run(example / "curf_sicd_example", fixture)


def main():
    """Test and remove an independent temporary installation."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cmake", "build", "source", "datadir", "libdir", "matx-package", "cccl-package"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="curf-sicd-sdk-") as work:
        verify(args, Path(work))


if __name__ == "__main__":
    main()
