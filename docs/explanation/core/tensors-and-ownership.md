<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Tensors, streams, and ownership

The Core SDK describes application-owned data with DLPack. A tensor descriptor
identifies an allocation and how an operation should interpret its elements.
Passing a descriptor allows a supported operation to use existing storage directly.
The caller owns the allocation and manages when other work can access it.

An immediate successful status means the operation accepted the call. For GPU work,
stream completion is a separate event. Consumers on the same stream are ordered
automatically. Consumers on another stream need a dependency. Keep inputs, outputs,
workspaces, and prepared state alive for all work that uses them, including graph replay.

The C interface reports status and optional diagnostics. C++ wrappers translate
observed call errors and provide conveniences for constructing arguments. Some
operations also report per-item status on the device. Read those values after the
operation completes. MatX integration exports an argument from its materialized
tensor and preserves the same call contract.

## A producer and a consumer on different streams

If a producer writes the input on stream A, record an event there after its final
write and make the processing stream B wait on it. If a downstream consumer uses
stream C, record another event on B after the cuRF call and wait on it in C.
Those events order device work. The application still owns the storage and keeps
it alive through its last use in C. An unrelated CPU read requires explicit
completion as well.

See the [tensor contract](../../reference/core/tensors.md) and
[API foundation](../../reference/core/foundation.md) for the precise rules.
