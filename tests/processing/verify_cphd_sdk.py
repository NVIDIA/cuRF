# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualify the optional I/O target from a relocated SDK and independent copied consumers."""

import argparse
import os
import pathlib
import re
import shutil
import subprocess

from verify_matx_sdk import verify_matx_sdk


def run(arguments, env=None):
    """Run a qualification command and enforce its expected exit status."""
    subprocess.run(arguments, check=True, env=env)


def main():
    """Run the verify cphd sdk qualification."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "source", "cmake", "ctest", "datadir"):
        parser.add_argument("--" + name, required=True)
    for name in ("matx-package", "cccl-package"):
        parser.add_argument("--" + name, default="")
    args = parser.parse_args()
    source, build = pathlib.Path(args.source), pathlib.Path(args.build)
    work = pathlib.Path(os.environ.get("CURF_SDK_TEST_ROOT", build)) / "cphd-sdk-validation"
    shutil.rmtree(work, ignore_errors=True)
    initial, prefix = work / "initial", work / "relocated"
    run([args.cmake, "--install", str(build), "--prefix", str(initial)])
    initial.rename(prefix)
    clients = work / "consumers"
    clients.mkdir(parents=True)
    for name in (
        "test_cphd.c",
        "test_cphd.cpp",
        "cphd_io_mismatch.cpp",
        "test_cphd_device.c",
        "test_cphd_device.cpp",
        "test_cphd_authoring.c",
        "test_cphd_authoring.cpp",
    ):
        shutil.copy2(source / "tests/processing" / name, clients / name)
    (clients / "tests/processing").mkdir(parents=True)
    shutil.copy2(
        source / "tests/processing/sar_test_support.hpp",
        clients / "tests/processing/sar_test_support.hpp",
    )
    shutil.copy2(clients / "test_cphd_authoring.cpp", clients / "test_cphd_authoring.cu")
    shutil.copy2(clients / "test_cphd.cpp", clients / "test_cphd.cu")
    shutil.copy2(clients / "test_cphd_device.cpp", clients / "test_cphd_device.cu")
    fixtures = build / "cphd-fixtures"
    (clients / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.30.4)\n"
        "project(CPHDInstalled LANGUAGES C CXX CUDA)\n"
        "find_package(cuRF CONFIG REQUIRED COMPONENTS processing cphd)\n"
        "find_package(CUDAToolkit REQUIRED)\n"
        "find_package(Threads REQUIRED)\n"
        "enable_testing()\n"
        "foreach(language IN ITEMS c cpp cu)\n"
        " add_executable(client_${language} test_cphd.${language})\n"
        " target_link_libraries(client_${language} PRIVATE cuRF::cphd CUDA::cuda_driver "
        "Threads::Threads)\n"
        " set_target_properties(client_${language} PROPERTIES C_STANDARD 11 C_EXTENSIONS OFF "
        "CXX_STANDARD 20 CXX_EXTENSIONS OFF CUDA_STANDARD 20 CUDA_RUNTIME_LIBRARY Shared)\n"
        " if(language STREQUAL c)\n"
        f' add_test(NAME c COMMAND client_c "{fixtures}/valid.cphd" "{fixtures}/sar_valid.cphd")\n'
        " else()\n"
        f' add_test(NAME ${{language}} COMMAND client_${{language}} "{fixtures}")\n'
        " endif()\n"
        "endforeach()\n"
        "foreach(language IN ITEMS c cpp cu)\n"
        " add_executable(device_${language} test_cphd_device.${language})\n"
        ' target_include_directories(device_${language} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")\n'
        " target_link_libraries(device_${language} PRIVATE cuRF::cphd CUDA::cudart "
        "CUDA::cuda_driver)\n"
        " set_target_properties(device_${language} PROPERTIES C_STANDARD 11 C_EXTENSIONS OFF "
        "CXX_STANDARD 20 CXX_EXTENSIONS OFF CUDA_STANDARD 20 CUDA_RUNTIME_LIBRARY Shared)\n"
        " if(language STREQUAL c)\n"
        f' add_test(NAME device_c COMMAND device_c "{fixtures}/valid.cphd")\n'
        " else()\n"
        f' add_test(NAME device_${{language}} COMMAND device_${{language}} "{fixtures}")\n'
        " endif()\n"
        "endforeach()\n"
        "foreach(language IN ITEMS c cpp cu)\n"
        " add_executable(author_${language} test_cphd_authoring.${language})\n"
        ' target_include_directories(author_${language} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")\n'
        " target_link_libraries(author_${language} PRIVATE cuRF::cphd CUDA::cudart)\n"
        " set_target_properties(author_${language} PROPERTIES C_STANDARD 11 C_EXTENSIONS OFF "
        "CXX_STANDARD 20 CXX_EXTENSIONS OFF CUDA_STANDARD 20 CUDA_RUNTIME_LIBRARY Shared)\n"
        "endforeach()\n"
        f'add_test(NAME author_c COMMAND author_c "{fixtures}/author_CI4_TOA_1.cphd" "'
        f'{work}/sdk-authored.cphd")\n'
        f'add_test(NAME author_cpp COMMAND author_cpp "{fixtures}")\n'
        "add_executable(mismatch cphd_io_mismatch.cpp)\n"
        "target_compile_features(mismatch PRIVATE cxx_std_20)\n"
        "target_link_libraries(mismatch PRIVATE cuRF::cphd)\n"
        "add_test(NAME io_mismatch COMMAND mismatch)\n"
    )
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    run(
        [
            args.cmake,
            "-S",
            str(clients),
            "-B",
            str(work / "build"),
            f"-DCMAKE_PREFIX_PATH={prefix}",
            "-DCMAKE_DISABLE_FIND_PACKAGE_tinyxml2=ON",
            "-DCMAKE_DISABLE_FIND_PACKAGE_MatX=ON",
            "-DCMAKE_DISABLE_FIND_PACKAGE_CCCL=ON",
        ],
        env,
    )
    run([args.cmake, "--build", str(work / "build"), "--parallel", "2"], env)
    run([args.ctest, "--test-dir", str(work / "build"), "--output-on-failure"], env)
    verify_matx_sdk(args, prefix, work, env, io=True)
    # Build the retained C/C++ image regression consumers against the installed SDK.
    example_source = source / "tests/processing/consumers"
    example_copy = work / "image-consumers"
    shutil.copytree(example_source, example_copy)
    run(
        [
            args.cmake,
            "-S",
            str(example_copy),
            "-B",
            str(work / "image-build"),
            f"-DCMAKE_PREFIX_PATH={prefix}",
            "-DCMAKE_DISABLE_FIND_PACKAGE_tinyxml2=ON",
            "-DCMAKE_DISABLE_FIND_PACKAGE_MatX=ON",
            "-DCMAKE_DISABLE_FIND_PACKAGE_CCCL=ON",
        ],
        env,
    )
    run(
        [
            args.cmake,
            "--build",
            str(work / "image-build"),
            "--parallel",
            "2",
            "--target",
            "curf_cphd_sar_c",
            "curf_cphd_sar_cpp",
        ],
        env,
    )
    for backend, fft_length, explicit_tx_rx in (
        ("direct_fp64", 63, False),
        ("block_taylor_fast", 64, False),
        ("direct_fp64", 63, True),
        ("block_taylor_two_leg_fp64", 64, True),
    ):
        scene = "scene_separate.cphd" if explicit_tx_rx else "scene.cphd"
        run(
            [
                os.sys.executable,
                str(source / "tests/processing/qualify_cphd_image.py"),
                "--c-executable",
                str(work / "image-build/curf_cphd_sar_c"),
                "--cpp-executable",
                str(work / "image-build/curf_cphd_sar_cpp"),
                "--file",
                str(fixtures / scene),
                "--grid",
                str(fixtures / "scene.grid"),
                "--backend",
                backend,
                "--fft-length",
                str(fft_length),
                *(["--explicit-tx-rx"] if explicit_tx_rx else []),
                *(
                    ["--first", "1", "--count", "7"]
                    if backend == "block_taylor_two_leg_fp64"
                    else []
                ),
                "--fixture-refusals",
            ],
            env,
        )
    # Build the native CPHD example from its installed sources, outside the repository.
    public_source = work / "public-example"
    shutil.copytree(
        prefix / args.datadir / "curf/examples/synthetic-aperture-radar/image_formation",
        public_source,
    )
    assert sorted(
        path.relative_to(public_source).as_posix() for path in public_source.rglob("*.cpp")
    ) == ["cpp/autofocus.cpp", "cpp/main.cpp"]
    assert not list(public_source.rglob("*.c")) and not list(public_source.rglob("*.cu"))
    public_build = work / "public-build"
    run(
        [
            args.cmake,
            "-S",
            str(public_source),
            "-B",
            str(public_build),
            f"-DCMAKE_PREFIX_PATH={prefix}",
            "-DCMAKE_DISABLE_FIND_PACKAGE_holoscan=ON",
            f"-DMatX_DIR={args.matx_package}",
            f"-DCCCL_DIR={args.cccl_package}",
            "-DCMAKE_DISABLE_FIND_PACKAGE_tinyxml2=ON",
        ],
        env,
    )
    run([args.cmake, "--build", str(public_build), "--parallel", "2"], env)
    run(
        [
            os.sys.executable,
            str(source / "tests/processing/qualify_image_formation.py"),
            "--executable",
            str(public_build / "curf_image_autofocus"),
            "--formation",
            str(public_build / "curf_image_formation"),
            "--work",
            str(work / "public-fixtures"),
        ],
        env,
    )

    if (prefix / "include/curf/io/sicd.h").exists():
        run(
            [
                os.sys.executable,
                str(source / "tests/processing/qualify_slant_plane.py"),
                "--formation",
                str(public_build / "curf_image_formation"),
                "--work",
                str(work / "public-sicd-fixtures"),
            ],
            env,
        )
        consumer = work / "slant-plane-consumers"
        consumer.mkdir()
        shutil.copy2(source / "tests/processing/test_slant_plane_c.c", consumer / "slant.c")
        shutil.copy2(source / "tests/processing/test_slant_plane_cpp.cpp", consumer / "slant.cpp")
        (consumer / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.30.4)\n"
            "project(InstalledSlantPlane LANGUAGES C CXX)\n"
            "find_package(cuRF CONFIG REQUIRED COMPONENTS processing cphd sicd)\n"
            "add_executable(slant slant.c)\n"
            "set_target_properties(slant PROPERTIES C_STANDARD 11 C_EXTENSIONS OFF "
            "C_STANDARD_REQUIRED ON)\n"
            "target_compile_options(slant PRIVATE -Wall -Wextra -Werror -pedantic-errors)\n"
            "target_link_libraries(slant PRIVATE cuRF::cphd cuRF::sicd)\n"
            "add_executable(slant_cpp slant.cpp)\n"
            "set_target_properties(slant_cpp PROPERTIES CXX_STANDARD 20 CXX_EXTENSIONS OFF "
            "CXX_STANDARD_REQUIRED ON)\n"
            "target_compile_options(slant_cpp PRIVATE -Wall -Wextra -Werror -pedantic-errors)\n"
            "target_link_libraries(slant_cpp PRIVATE cuRF::cphd cuRF::sicd)\n"
        )
        run(
            [
                args.cmake,
                "-S",
                str(consumer),
                "-B",
                str(consumer / "build"),
                f"-DCMAKE_PREFIX_PATH={prefix}",
                "-DCMAKE_DISABLE_FIND_PACKAGE_MatX=ON",
                "-DCMAKE_DISABLE_FIND_PACKAGE_CCCL=ON",
                "-DCMAKE_DISABLE_FIND_PACKAGE_tinyxml2=ON",
            ],
            env,
        )
        run([args.cmake, "--build", str(consumer / "build")], env)
        fixture = work / "public-sicd-fixtures/late.cphd"
        run([str(consumer / "build/slant"), str(fixture)], env)
        run([str(consumer / "build/slant_cpp"), str(fixture), str(work / "slant.nitf")], env)
    else:
        disabled = subprocess.run(
            [str(public_build / "curf_image_formation"), "--output-format", "sicd"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert disabled.returncode != 0 and "CURF_BUILD_SICD=ON" in disabled.stderr

    # Metadata headers must work in isolation without CUDA, DLPack or any other SDK header.
    pure = work / "pure/curf/io"
    pure.mkdir(parents=True)
    for extension in ("h", "hpp"):
        shutil.copy2(prefix / "include/curf/io" / f"cphd_metadata.{extension}", pure)
    (work / "pure.c").write_text(
        "#include <curf/io/cphd_metadata.h>\nint main(void) { return 0; }\n"
    )
    (work / "pure.cpp").write_text(
        "#include <curf/io/cphd_metadata.hpp>\nint main() { return 0; }\n"
    )
    for compiler, standard, extension in (("cc", "c11", "c"), ("c++", "c++20", "cpp")):
        run(
            [
                compiler,
                f"-std={standard}",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pedantic-errors",
                f"-I{work / 'pure'}",
                "-fsyntax-only",
                str(work / f"pure.{extension}"),
            ]
        )
    library = next(prefix.rglob("libcurf_cphd.so"))
    exports = subprocess.check_output(["nm", "-D", "--defined-only", str(library)], text=True)
    actual = {line.split()[-1] for line in exports.splitlines()}
    expected = set(
        re.findall(
            r"^\s+(curf_\w+);", (source / "cmake/processing/io_exports.map").read_text(), re.M
        )
    )
    assert actual == expected, (actual, expected)
    closure = subprocess.check_output(["readelf", "-d", str(library)], text=True)
    assert "tinyxml" not in closure.lower(), (
        "Qualified source build should contain private static XML"
    )
    print(
        "CPHD relocated C/C++/CUDA consumers, metadata isolation, exports and mismatch checks "
        "passed"
    )


if __name__ == "__main__":
    main()
