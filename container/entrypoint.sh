#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

for curf_id_name in HOST_UID HOST_GID; do
    curf_id_value="${!curf_id_name:-1000}"
    if [[ ! "$curf_id_value" =~ ^[0-9]+$ ]] || (( 10#$curf_id_value == 0 )); then
        printf '%s must be a positive numeric ID\n' "$curf_id_name" >&2
        exit 2
    fi
done
curf_uid="${HOST_UID:-1000}"
curf_gid="${HOST_GID:-1000}"
if [[ "$(id -u)" != 0 ]]; then
    printf 'The image entrypoint must start as root to map the dev account.\n' >&2
    exit 2
fi
if ! getent group "$curf_gid" >/dev/null; then
    groupadd --gid "$curf_gid" "curf-${curf_gid}"
fi
if [[ "$(id -u dev)" != "$curf_uid" || "$(id -g dev)" != "$curf_gid" ]]; then
    usermod --uid "$curf_uid" --gid "$curf_gid" dev
    # This is container-owned state. Never change ownership of the source bind.
    chown -R "$curf_uid:$curf_gid" /home/dev
fi
install -d -o "$curf_uid" -g "$curf_gid" /home/dev/.cache
runuser -u dev -- git config --global --add safe.directory /workspace/curf
runuser -u dev -- git config --global --add safe.directory '/workspace/curf/.worktrees/*'
if [[ -n "${CURF_CHECKOUT:-}" ]]; then
    runuser -u dev -- git config --global --add safe.directory "$CURF_CHECKOUT"
    runuser -u dev -- git config --global --add safe.directory "$CURF_CHECKOUT/.worktrees/*"
fi
exec runuser -u dev -- "$@"
