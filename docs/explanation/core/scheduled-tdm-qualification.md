<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Scheduled TDM and snapshot qualification

## Scheduled layouts and sparse gathers

Independent indexing and signed-phase references check layout conversion, virtual channel order, principal-interval and folded Doppler compensation, and sparse boundaries. Tests cover strided layouts, inactive rows, and device status.

## Capture coverage

Fixed-signature replay covers dense and prepared gathers with changed selections, counts, and folds. Inline schedules up to 512 transmitters and eager staging above that threshold were exercised. The [TDM reference](../../reference/core/tdm-and-snapshots.md) specifies preparation and lifetime requirements.
