<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Build in the development container

The development image holds every tool and library cuRF's build needs, at the versions it
is tested with: Ubuntu 24.04, CUDA 13.0.2, GCC 13, CMake 3.30.4, CCCL 3.3.4, MatX 1.1.0 and the
OptiX 9.0 headers. This guide builds the image from the recipe in the repository and starts a
container that works on your checkout.

The image is x86-64 only. On ARM, [install the dependencies](build-and-install.md#requirements) instead.

## Before you start

You need:

- Linux x86-64 with an NVIDIA GPU of compute capability 8.0 or newer and its driver. CUDA 13
  needs an R580 or newer driver.
- Docker with the NVIDIA Container Toolkit, so that containers can use the GPU.
- Network access while the image builds: it downloads the pinned sources and an Ubuntu package
  snapshot, and checks each download against its recorded SHA-256.
- A checkout of cuRF.

## Build the image

From the repository root:

```bash
mkdir -p build
docker build --platform linux/amd64 \
  --file container/Dockerfile \
  --tag curf-dev:latest \
  --build-arg BUILD_JOBS=4 \
  --build-arg 'CUDA_ARCHITECTURES=80;86;87;89;90;100;120' \
  --iidfile build/image.id \
  container
```

`BUILD_JOBS` sets the parallel jobs of the dependency builds and accepts 1 through 4. `CUDA_ARCHITECTURES` are the
architectures the dependencies are built for; keep the list, or narrow it to your GPU's. The
image ID is written to `build/image.id`.

## Start a container

```bash
bash container/launch.sh \
  --checkout "$PWD" \
  --name curf-dev \
  --image "$(cat build/image.id)" \
  --gpu 0
```

The container mounts your checkout read/write at `/workspace/curf` and keeps running in the
background. `--gpu` is the physical GPU index, in PCI bus order (`nvidia-smi` lists them), that
commands in the container use by default; inside the container it is CUDA device 0. The helper
refuses a name that is already taken and a second container for the same checkout; it never
stops or removes a container.

## Run commands in it

Open a shell in the container as its `dev` user, at the checkout:

```bash
docker exec -it --user dev --workdir /workspace/curf \
  --env CUDA_DEVICE_ORDER=PCI_BUS_ID --env CUDA_VISIBLE_DEVICES=0 \
  curf-dev bash
```

Pass the GPU again with `CUDA_VISIBLE_DEVICES` on every `docker exec`. Files you create under
`/workspace/curf` appear in your checkout, owned by your user.

In the container, `CMAKE_PREFIX_PATH` already points at the dependencies (`/opt/curf/deps`)
and `LD_LIBRARY_PATH` holds their libraries and CUDA's, so the build needs no extra paths.

## Check the image (optional)

```bash
bash /opt/curf/image/verify.sh /workspace/curf/build/image-check
```

The script logs the tool versions and builds and runs small programs that use the visible GPU:
a CUDA kernel, MatX, CCCL, cuFFT, cuBLAS, and OptiX driver initialization. If it passes, the
driver and the container toolkit work.

## Next

[Build and install cuRF](build-and-install.md), in the container shell. The
[container README](../../../container/README.md) has the full details of the image: the dependency
lock, licenses and how CI uses it.
