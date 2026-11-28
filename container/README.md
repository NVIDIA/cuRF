<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
SPDX-License-Identifier: Apache-2.0
-->

# Development image

This directory holds the recipe for the development image and a helper that creates a container
for a checkout. The image targets **Linux x86-64**, Ubuntu 24.04, CUDA **13.0.2**, GCC **13**,
CMake **3.30.4** and C++20. The base is an immutable amd64 manifest, not a floating tag.

## Dependency lock

[`sources.lock.tsv`](sources.lock.tsv) gives each source URL, version, commit where available,
and SHA-256. The image build verifies the archive bytes before it extracts them, so a changed
archive at the same release URL fails the build.
[`test-requirements.lock`](test-requirements.lock) fixes the Python wheels and their hashes. No
dependency uses `latest`.

| Dependency | Version | Build use | Run use |
|---|---|---|---|
| CUDA development image | 13.0.2, amd64 digest in Dockerfile | nvcc, runtime headers, cuFFT, cuBLAS and cuRAND | CUDA shared libraries; host supplies the NVIDIA driver |
| Ubuntu archive | `20261121T000000Z`, Noble | GCC 13, clang-format and clang-tidy 18, Doxygen, Ninja, Git, Python, spdlog, yaml-cpp and OpenSSL | C/C++ runtime, YAML, logging and crypto libraries |
| CMake | 3.30.4 | SDK, dependency and consumer configuration | Development commands |
| MatX | 1.1.0 | Header-only tensor/math API; 64-bit indexing and NVTX enabled | CUDA kernels instantiated by consumers |
| Public CCCL | 3.3.4 | Public MatX and SDK headers/configuration | Consumer kernels |
| tinyxml2 | 11.0.0, static PIC | Private bounded CPHD XML parser | Embedded in the CPHD shared library |
| CPM | 0.42.0 | MatX's dependency configuration, offline | None |
| OptiX headers | 9.0.0 | Compile-time ray-tracing API | Host driver must supply a compatible OptiX runtime |
| NumPy, SciPy, PyYAML, pytest, Ruff and their dependencies | Exact versions in the wheel lock | Python test drivers and lint | Tests and example scripts only |

The build records the complete package versions in `/opt/curf/image/dpkg-manifest.tsv`. Source
licenses are kept under `/opt/curf/image/licenses/`; OptiX keeps its release tree and license.
The image build explicitly upgrades glibc and OpenSSL runtime/development packages
and rejects versions below the reviewed security floors.


Public dependencies install under `/opt/curf/deps`. Configure with
`CMAKE_PREFIX_PATH=/opt/curf/deps`, as the image environment does. The upstream targets are
`matx::matx` and `CCCL::CCCL`. The SDK host compiler is `g++-13`. The unversioned `clang-format`
and `clang-tidy` commands link to their version-18 tools.

MatX 1.1.0 asks for CCCL 3.3.0 by default; its supported RAPIDS override
([`rapids-override.json`](rapids-override.json)) selects 3.3.4, and its CMake fetching is
disconnected, so the build uses only the checked sources. A few example study scripts use CuPy,
which the image does not include; install it in a private environment to run them.

## Build the image

Fetching the pinned sources and the Ubuntu snapshot needs network access.

```bash
docker build --platform linux/amd64 \
  --file container/Dockerfile \
  --tag curf-dev:latest \
  --build-arg BUILD_JOBS=4 \
  --build-arg 'CUDA_ARCHITECTURES=80;86;87;89;90;100;120' \
  --iidfile build/image.id \
  container
```

The architectures are build inputs for the dependencies; they do not prove that each GPU was
tested. Do not use `native`: an image build does not need a GPU.

## Create a container

```bash
GPU=0
bash container/launch.sh \
  --checkout "$PWD" \
  --name curf-dev \
  --image "$(cat build/image.id)" \
  --gpu "$GPU"
```

The helper refuses an existing name and a second container for the same checkout; it never
removes, stops or replaces a container. It labels the container `curf.workload=dev` and
`curf.checkout=<checkout>`, and mounts the checkout read/write at `/workspace/curf`, plus
read-only at its host path so Git can follow absolute worktree paths. The container gets private
IPC, a bridge network, 1 GiB shared memory, 32 CPUs and 64 GiB memory.

- `--gpu` sets the default `CUDA_VISIBLE_DEVICES` in PCI bus order. Pass the mask again on every
  `docker exec`; inside the process the GPU is logical device 0.

`HOST_UID` and `HOST_GID` map the container's `dev` account at startup. The entrypoint changes
ownership only in `/home/dev`, never on the source mount, then runs the command as `dev`.

## Verify the image

```bash
docker exec --user dev --workdir /workspace/curf \
  --env CUDA_DEVICE_ORDER=PCI_BUS_ID --env CUDA_VISIBLE_DEVICES="$GPU" \
  curf-dev bash /opt/curf/image/verify.sh /workspace/curf/build/image-check
```

The script logs tool versions, records installed packages, and builds and runs the smoke targets
for the visible GPU's compute capability: yaml-cpp, OpenSSL and spdlog on the host, and on the GPU
one visible device, a CUDA kernel, MatX, CCCL, cuFFT, cuBLAS, the OptiX headers, and OptiX driver
initialization and device-context creation. OptiX 9.0 requires an R570 or newer driver
([NVIDIA release requirements](https://github.com/NVIDIA/optix-dev/releases/tag/v9.0.0)); the R580
stack on DGX Spark meets that minimum. The smoke check does not exercise ray tracing; run the
SDK's `complex_scene.*` tests for that coverage. This image remains x86-64; native ARM source
builds use the same OptiX headers.

Merge requests that change `container/` build a commit-specific CI image before
lint and build. This prevents the MatX 1.1.0/64-bit upgrade from accidentally
running against the previous image. The quick `processing` job enables CPHD,
image formation and focused DSP tests, including relocated installed consumers;
the full GPU tier also runs compute-sanitizer checks. Independent SARkit
interoperability uses an optional Python environment and is not enabled in CI.
The maximum-FFT stress profile stays disabled.
