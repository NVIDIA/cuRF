<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Keyed Philox RNG

The public contract is `curf/core/rng.hpp`. The sole `curf::RngKey`
comes from the common core types. All identities describe model work. No draw
uses a thread, block, launch, buffer position, registration order, or GPU ID.

`namespace_hash` is FNV-1a-64 over the unsigned bytes of the declared name,
without a terminator. It starts at `0xcbf29ce484222325` and multiplies by
`0x100000001b3` after each byte XOR. Names have 1 to 255 bytes. The setup
registry reserves at most 4096 records. Duplicate declarations and hash
collisions fail. A different registration order does not change a namespace ID.

Let `M(x)` apply the following unsigned 64-bit operations in order:

```text
x ^= x >> 30
x *= 0xbf58476d1ce4e5b9
x ^= x >> 27
x *= 0x94d049bb133111eb
x ^= x >> 31
```

Every multiplication and addition uses arithmetic modulo 2^64. The key hash is:

```text
k0 = M(M(M(seed XOR 0x243f6a8885a308d3) XOR namespace_id) XOR entity_id)
k1 = M(M(M(seed XOR 0x13198a2e03707344) XOR namespace_id) XOR entity_id)
```

The seed, namespace ID, and entity ID are unsigned 64-bit values. The key hash
uses all bits. A hash does not give a mathematical guarantee against collisions.
Namespace collisions are checked across all declarations in the registry.

The transmission ID is a nonnegative signed 64-bit value. The `-1` sentinel
is invalid. The carrier ID is in `[0,2^32-1]`. The word draw ID is in
`[0,2^34-1]`. `make_index` accepts wide carrier and draw arguments and checks
their bounds before it writes the typed index. Checked draw functions return
`false` for invalid inputs. They do not change output arguments on failure.

Counter lanes and output selection are:

| Lane | Input |
|---|---|
| c0 | low32(transmission) XOR low32(k1) |
| c1 | high32(transmission) XOR high32(k1) |
| c2 | carrier ID |
| c3 | draw ID >> 2 |
| output | lane `draw ID & 3` |

Philox key lanes are low32(k0), high32(k0). This mapping is injective for
the supported identities within one key. `philox4x32_10` also exposes the
unkeyed primitive for an independent raw-word reference. It accepts all
128 counter bits and all 64 key bits.

Uniform draws use `float(word >> 8) * 2^-24` and have range `[0,1)`.
Normal draws use Box-Muller with open uniforms from adjacent raw draws.
The open uniform is `(float(word >> 9) + 0.5f) * 2^-23`; its endpoints are
`2^-24` and `1-2^-24`. Normal draw `2*p` selects the cosine result. Draw
`2*p+1` selects the sine result from the same pair. `normal_pair` requires
an even draw ID. Uniform and normal functions share raw draw identities.
Use separate declared namespaces when the distributions must be independent.
Raw words and uniform values match exactly on host and device. Normal results
can differ with the floating point math library; tests use an absolute bound.

The optional `curf/core/rng_matx.hpp` defines a rank-one MatX generator.
Its borrowed `Sample` array supplies a full key and semantic draw identity for
each element. Reordering, slicing, and halo copies preserve those identities.
The array must remain alive until the executor completes. A CUDA executor
requires device-accessible records. A host executor requires host-accessible
records. The generator does not allocate or synchronize. Its count is checked
against the range `[1,INT32_MAX]` for the signed 32-bit MatX index limit. Invalid record identities return
zero for raw output and NaN for floating output; callers must validate them.

Primary raw-word references:
[Random123 Philox definition](https://github.com/DEShawResearch/random123/blob/main/include/Random123/philox.h)
and [Random123 known-answer vectors](https://github.com/DEShawResearch/random123/blob/main/tests/kat_vectors).
Tests also compare CUDA outputs with the installed cuRAND primitive.

The internal suite has four CTest cases: `rng.host`, `rng.registry_failure`,
`rng.device`, and `rng.matx`. Host checks use a fixed sample count of 262144.
The uniform mean must be within 0.003 of 0.5 and the variance within 0.002 of
1/12. The normal mean must be within 0.015 of zero and the variance within 0.025
of one. Absolute cross correlation must be at most 0.015 for changes to
namespace, entity, transmission, and carrier. Normal host/device and MatX
comparisons use absolute error at most 0.00001. Raw words and uniform values
require exact equality.

The device test compares every individual key and counter bit with the installed
cuRAND raw primitive. It also changes chunk size, block size, and launch order.
The MatX test uses both host and CUDA executors, expression fusion, reordered
records, chunked views, invalid-record sentinels, and CUDA graph replay. Registry
tests force each setup allocation to fail and check that registration does not
allocate. Duplicate declarations and capacity errors run as tests. The distinct
name hash-collision branch also rejects a collision, but no test covers it: no
non-NUL FNV-1a-64 collision fixture is available.

No test builds a project against the installed SDK that includes only the
installed RNG headers and links the imported `cuRF::common` target; the four
tests build in the SDK's own tree.
