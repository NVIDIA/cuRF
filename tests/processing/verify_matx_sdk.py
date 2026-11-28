# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualify optional MatX integration independently of ordinary installed consumers."""

import json
import pathlib
import shutil
import subprocess


def verify_matx_sdk(args, prefix, work, env, *, io=False):
    """Check dependency absence, required-component failure, and an installed CUDA consumer."""
    source = pathlib.Path(args.source)
    ordinary = work / "matx-optional-missing"
    ordinary.mkdir(parents=True)
    declaration = ordinary / "CMakeLists.txt"
    declaration.write_text(
        "cmake_minimum_required(VERSION 3.30.4)\n"
        "project(OptionalMatX LANGUAGES CXX)\n"
        "find_package(cuRF CONFIG REQUIRED COMPONENTS processing OPTIONAL_COMPONENTS matx)\n"
        "if(NOT TARGET cuRF::curf OR cuRF_matx_FOUND OR TARGET cuRF::matx)\n"
        ' message(FATAL_ERROR "Optional MatX absence affected processing discovery")\n'
        "endif()\n"
    )
    common = [
        f"-DCMAKE_PREFIX_PATH={prefix}",
        "-DCMAKE_DISABLE_FIND_PACKAGE_MatX=ON",
        "-DCMAKE_DISABLE_FIND_PACKAGE_CCCL=ON",
    ]
    subprocess.run(
        [args.cmake, "-S", str(ordinary), "-B", str(ordinary / "optional"), *common],
        check=True,
        env=env,
    )
    declaration.write_text(
        declaration.read_text().replace(
            "COMPONENTS processing OPTIONAL_COMPONENTS matx", "COMPONENTS processing matx"
        )
    )
    missing = subprocess.run(
        [args.cmake, "-S", str(ordinary), "-B", str(ordinary / "required"), *common],
        capture_output=True,
        text=True,
        env=env,
    )
    assert missing.returncode != 0 and "curf" in (missing.stdout + missing.stderr).lower()
    # Forward real package headers, changing only a feature definition in the
    # exported target. The SDK and its independent probe must both see the wrapper.
    package = pathlib.Path(args.matx_package)
    config = next(
        p for p in package.iterdir() if p.name.lower() in {"matxconfig.cmake", "matx-config.cmake"}
    )
    version = next(
        p
        for p in package.iterdir()
        if p.name.lower() in {"matxconfigversion.cmake", "matx-config-version.cmake"}
    )
    for name, mutation, diagnostic in (
        (
            "cache-enabled",
            "get_target_property(definitions matx::matx INTERFACE_COMPILE_DEFINITIONS)\n"
            'list(FILTER definitions EXCLUDE REGEX "^MATX_DISABLE_CUB_CACHE($|=)")\n'
            "set_property(TARGET matx::matx PROPERTY INTERFACE_COMPILE_DEFINITIONS "
            '"${definitions}")\n',
            "requires MATX_DISABLE_CUB_CACHE",
        ),
        (
            "index32",
            "target_compile_definitions(matx::matx INTERFACE MATX_INDEX_32_BIT)\n",
            "requires 64-bit MatX indices",
        ),
    ):
        invalid = work / f"matx-invalid-{name}"
        invalid.mkdir()
        wrapper = invalid / "package"
        wrapper.mkdir()
        (wrapper / "MatXConfig.cmake").write_text(f"include([==[{config}]==])\n" + mutation)
        (wrapper / "MatXConfigVersion.cmake").write_text(f"include([==[{version}]==])\n")
        (invalid / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.30.4)\n"
            "project(MatXFeatureMismatch LANGUAGES CXX)\n"
            "find_package(cuRF CONFIG REQUIRED COMPONENTS processing matx)\n"
        )
        result = subprocess.run(
            [
                args.cmake,
                "-S",
                str(invalid),
                "-B",
                str(invalid / "build"),
                f"-DCMAKE_PREFIX_PATH={prefix}",
                f"-DMatX_DIR={wrapper}",
                f"-DCCCL_DIR={args.cccl_package}",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        (invalid / "configure.log").write_text(result.stdout + result.stderr)
        probe = invalid / "build/cuRFCCCLHeaders.log"
        assert result.returncode != 0 and probe.is_file(), invalid
        assert diagnostic in probe.read_text(), invalid
    client = work / "matx-consumer"
    client.mkdir(parents=True)
    shutil.copy2(source / "tests/processing/test_matx_interop.cu", client / "client.cu")
    components = "processing matx cphd" if io else "processing matx"
    extra = (
        "target_link_libraries(client PRIVATE cuRF::cphd)\n"
        "target_compile_definitions(client PRIVATE CURF_TEST_MATX_IO=1)\n"
        if io
        else ""
    )
    (client / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.30.4)\n"
        "project(NativeMatXConsumer LANGUAGES CXX CUDA)\n"
        f"find_package(cuRF CONFIG REQUIRED COMPONENTS {components})\n"
        "add_executable(client client.cu)\n"
        "set_target_properties(client PROPERTIES CUDA_RUNTIME_LIBRARY Shared)\n"
        "target_link_libraries(client PRIVATE cuRF::matx)\n" + extra
    )
    metadata = json.loads((prefix / args.datadir / "curf/build-info.json").read_text())
    build = work / "matx-build"
    subprocess.run(
        [
            args.cmake,
            "-S",
            str(client),
            "-B",
            str(build),
            f"-DCMAKE_PREFIX_PATH={prefix}",
            f"-DCMAKE_CUDA_ARCHITECTURES={metadata['configured_cuda_architectures']}",
            f"-DMatX_DIR={args.matx_package}",
            f"-DCCCL_DIR={args.cccl_package}",
        ],
        check=True,
        env=env,
    )
    subprocess.run([args.cmake, "--build", str(build), "--parallel", "2"], check=True, env=env)
    command = [str(build / "client")]
    if io:
        command.append(str(pathlib.Path(args.build) / "cphd-fixtures"))
    subprocess.run(command, check=True, env=env)


def verify_native_matx_sdk(args, prefix, work, env):
    """Build the composed native/checked consumer from copied source against the relocated SDK."""
    client = work / "native-matx-consumer"
    client.mkdir(parents=True)
    shutil.copy2(
        pathlib.Path(args.source) / "tests/processing/test_native_interop.cu",
        client / "client.cu",
    )
    (client / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.30.4)\n"
        "project(NativeCheckedConsumer LANGUAGES CXX CUDA)\n"
        "find_package(cuRF CONFIG REQUIRED COMPONENTS core processing matx)\n"
        "add_executable(client client.cu)\n"
        "set_target_properties(client PROPERTIES CUDA_RUNTIME_LIBRARY Shared)\n"
        "target_link_libraries(client PRIVATE cuRF::core cuRF::matx)\n"
        "enable_testing()\n"
        "add_test(NAME installed.native_interop COMMAND client)\n"
        "set_tests_properties(installed.native_interop PROPERTIES TIMEOUT 60)\n"
    )
    metadata = json.loads((prefix / args.datadir / "curf/build-info.json").read_text())
    build = work / "native-matx-build"
    subprocess.run(
        [
            args.cmake,
            "-S",
            str(client),
            "-B",
            str(build),
            f"-DCMAKE_PREFIX_PATH={prefix}",
            f"-DCMAKE_CUDA_ARCHITECTURES={metadata['configured_cuda_architectures']}",
            f"-DMatX_DIR={args.matx_package}",
            f"-DCCCL_DIR={args.cccl_package}",
        ],
        check=True,
        env=env,
    )
    subprocess.run([args.cmake, "--build", str(build), "--parallel", "2"], check=True, env=env)
    subprocess.run(
        [args.ctest, "--test-dir", str(build), "--output-on-failure"], check=True, env=env
    )
