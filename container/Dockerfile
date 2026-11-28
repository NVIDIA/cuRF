# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

# The amd64 manifest is fixed. This recipe does not build a Jetson image.
FROM nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:0eee3094c71518ad31d011a594ae6ed6de72959ee07e318cb31cffe71690e90c

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
ARG BUILD_JOBS=4
ARG CUDA_ARCHITECTURES="80;86;87;89;90;100;120"

LABEL org.opencontainers.image.title="curf development" \
      org.opencontainers.image.description="CUDA 13 / C++20 radar simulation SDK" \
      curf.image.platform="linux/amd64" \
      curf.image.cuda="13.0.2" \
      curf.image.ubuntu-snapshot="20261121T000000Z"

# Replace external apt sources: CUDA/NVTX remain those in the pinned base.
# Ubuntu's signed dated archive fixes system package selection and dependencies.
# Explicit runtime packages upgrade the old base-image copies; apt install alone
# would otherwise leave a dependency in place when it already satisfies a minimum.
# Security version floors and advisory evidence: security-review.md.
RUN rm -f /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources \
    && printf '%s\n' \
       'deb [signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg check-valid-until=no] https://snapshot.ubuntu.com/ubuntu/20261121T000000Z noble main universe' \
       'deb [signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg check-valid-until=no] https://snapshot.ubuntu.com/ubuntu/20261121T000000Z noble-updates main universe' \
       'deb [signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg check-valid-until=no] https://snapshot.ubuntu.com/ubuntu/20261121T000000Z noble-security main universe' \
       > /etc/apt/sources.list \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
       ca-certificates curl git gcc-13 g++-13 ninja-build \
       clang-format-18 clang-tidy-18 doxygen \
       libspdlog-dev libyaml-cpp-dev libssl-dev python3 python3-venv util-linux \
       libc6 libc-bin libc6-dev libc-dev-bin libssl3t64 openssl \
    && for package in libc6 libc-bin libc6-dev libc-dev-bin; do \
         installed="$(dpkg-query -W -f='${Version}' "$package")"; \
         printf '%s\t%s\n' "$package" "$installed"; \
         dpkg --compare-versions "$installed" ge 2.39-0ubuntu8.12 || exit 1; \
       done \
    && for package in libssl3t64 libssl-dev openssl; do \
         installed="$(dpkg-query -W -f='${Version}' "$package")"; \
         printf '%s\t%s\n' "$package" "$installed"; \
         dpkg --compare-versions "$installed" ge 3.0.13-0ubuntu3.16 || exit 1; \
       done \
    && ln -sf /usr/bin/clang-format-18 /usr/local/bin/clang-format \
    && ln -sf /usr/bin/clang-tidy-18 /usr/local/bin/clang-tidy \
    && rm -rf /var/lib/apt/lists/*

COPY sources.lock.tsv /opt/curf/image/sources.lock.tsv
COPY rapids-override.json /opt/curf/image/rapids-override.json
COPY test-requirements.lock /opt/curf/image/test-requirements.lock
COPY install-dependencies.sh /opt/curf/image/install-dependencies.sh
RUN BUILD_JOBS="${BUILD_JOBS}" CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" \
    bash /opt/curf/image/install-dependencies.sh

ENV CC=gcc-13 \
    CXX=g++-13 \
    CUDAHOSTCXX=g++-13 \
    CUDACXX=/usr/local/cuda/bin/nvcc \
    CUDA_HOME=/usr/local/cuda \
    CMAKE_PREFIX_PATH=/opt/curf/deps \
    CURF_OPTIX_INCLUDE_DIR=/opt/nvidia/OptiX-9.0.0/include \
    PATH=/opt/curf/venv/bin:/opt/cmake-3.30.4/bin:/usr/local/cuda/bin:/usr/local/nvidia/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LD_LIBRARY_PATH=/opt/curf/deps/lib:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    CURF_BUILD_JOBS=4 \
    CMAKE_BUILD_PARALLEL_LEVEL=4 \
    XDG_CACHE_HOME=/home/dev/.cache

# The startup script maps dev to the specified host UID/GID before dropping root.
RUN if getent passwd ubuntu >/dev/null; then userdel ubuntu; fi \
    && if ! getent group 1000 >/dev/null; then groupadd --gid 1000 dev; fi \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash dev \
    && mkdir -p /workspace/curf /opt/curf/image/smoke \
    && dpkg-query -W -f='${Package}\t${Version}\n' > /opt/curf/image/dpkg-manifest.tsv

COPY entrypoint.sh /opt/curf/image/entrypoint.sh
COPY verify.sh /opt/curf/image/verify.sh
COPY smoke/ /opt/curf/image/smoke/
WORKDIR /workspace/curf
ENTRYPOINT ["/bin/bash", "/opt/curf/image/entrypoint.sh"]
CMD ["sleep", "infinity"]
