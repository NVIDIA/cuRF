#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

usage() {
    printf '%s\n' \
        'Usage: launch.sh --checkout ABSOLUTE_ROOT --name UNIQUE_NAME --image IMAGE_ID_OR_DIGEST' \
        '                 --gpu PHYSICAL_INDEX' \
        'Creates a development container for a curf checkout. It never removes, stops or' \
        'replaces an existing container.' \
        '  --gpu           default CUDA_VISIBLE_DEVICES (PCI bus order) for commands in the container'
}
checkout=''
name=''
image=''
gpu=''
while (( $# )); do
    case "$1" in
        --checkout|--name|--image|--gpu)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            case "$1" in
                --checkout) checkout="$2" ;;
                --name) name="$2" ;;
                --image) image="$2" ;;
                --gpu) gpu="$2" ;;
            esac
            shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
if [[ "$checkout" != /* || -z "$name" || -z "$image" || ! "$gpu" =~ ^[0-9]+$ ]]; then
    usage >&2; exit 2
fi
if [[ "$checkout" == *,* || "$checkout" == *$'\n'* ]]; then
    printf 'Paths cannot contain a comma or newline: %s\n' "$checkout" >&2; exit 2
fi
checkout="$(realpath -e -- "$checkout")"
if [[ ! -d "$checkout/.git" ]]; then
    printf 'Select the checkout root, which contains .git.\n' >&2
    exit 2
fi
if docker container inspect "$name" >/dev/null 2>&1; then
    printf 'Container name already exists: %s. Select a new name.\n' "$name" >&2
    exit 2
fi
mapfile -t existing < <(
    docker ps --all --filter 'label=curf.workload=dev' \
        --filter "label=curf.checkout=$checkout" --format '{{.ID}}'
)
if (( ${#existing[@]} )); then
    printf 'A development container already exists for this checkout: %s\n' "${existing[*]}" >&2
    exit 2
fi
# Resolve the selected tag once. Docker run then uses the immutable local image ID.
image_id="$(docker image inspect --format '{{.Id}}' "$image")"
test "$(docker image inspect --format '{{.Architecture}}' "$image_id")" = amd64

# The runtime exposes every GPU; CUDA_VISIBLE_DEVICES selects the one this checkout uses.
# Pass the mask again on each docker exec rather than relying on this default.
docker run --detach --name "$name" \
    --label curf.workload=dev \
    --label "curf.checkout=$checkout" \
    --runtime=nvidia --gpus=all \
    --network=bridge --ipc=private --shm-size=1g \
    --cpus=32 --memory=64g --memory-swap=64g \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    --env CUDA_DEVICE_ORDER=PCI_BUS_ID --env "CUDA_VISIBLE_DEVICES=$gpu" \
    --env NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    --env CURF_BUILD_JOBS=4 --env CMAKE_BUILD_PARALLEL_LEVEL=4 \
    --env "HOST_UID=$(id -u)" --env "HOST_GID=$(id -g)" \
    --env "CURF_CHECKOUT=$checkout" \
    --mount "type=bind,source=$checkout,target=/workspace/curf" \
    --mount "type=bind,source=$checkout,target=$checkout,readonly" \
    --workdir /workspace/curf "$image_id"
