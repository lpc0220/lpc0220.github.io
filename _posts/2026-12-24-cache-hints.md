---
layout: post
title: "Check What a Cache Hint Compiles To, and Warm L1 Only with the Valid-Address Prefetch"
author: "Pengcheng Li"
date: "2026-12-24"
description: "Prefetch and cache-hint forms are requests the hardware may ignore; read the SASS each one becomes and measure the access it should speed up, because on GB200 only the valid-address prefetch filled L1."
series: "Effective GPU Kernel Programming · Item 130"
---

*Effective GPU Kernel Programming · Item 130*

## A hint is a request, not a fill

PTX has many ways to ask the memory system to fetch or keep data: `prefetch`, `prefetchu`, `prefetch.tensormap`, eviction priorities, cache-policy tokens from `createpolicy`, and read-only load qualifiers. All are hints. The name of a form says little about what it does. Two checks settle it: dump the SASS to see which instruction the compiler emitted, then measure whether the access the hint was meant to help actually got faster.

| Goal | PTX form | SASS | Evidence |
| --- | --- | --- | --- |
| Have a line in L1 before a per-thread load | `prefetch.L1::32B.valid_addr` | `LDG.E.U8 RZ` | GB200: later loads hit L1, 38 cycles |
| (does not do it) | `prefetch.global.L1`, `prefetchu.L1` | `CCTL.E.PF1` | GB200: later loads still go to L2 |
| Have a line in L2 | `prefetch.global.L2`, `.L2::evict_last` | `CCTL.E.PF2`, `CCTL.E.PML2` | GB200: L2 hit, 290–490 cycles instead of ~860 from DRAM |
| Have the tensor map ready for the first TMA copy | `prefetch.tensormap` | `UTMACCTL.PF` | GB200 decode attention: up to 1.97% on short shapes |
| Evict-last priority on a bulk L2 prefetch | `cp.async.bulk.prefetch.L2.global.L2::evict_last` | `UBLKL2CCTL.PM`, no policy operand | Lowering only (Rubin target) |
| Immutable value at a warp-uniform address | `ld.u32.proxy::readonly` | `LDCU` into a uniform register | Lowering only |
| Read-only data at per-thread addresses | `ld.global.nc` | `LDG.E.CONSTANT` | Lowering only |

## Only one prefetch form filled L1 on GB200

`prefetch.global.L1` and `prefetchu.L1` compile to a cache-control instruction, `CCTL.E.PF1`. In a GB200 probe, loads issued long after these prefetches still went to L2. PTX ISA 9.4 adds `prefetch.L1::32B.valid_addr` (sm_90 and later). It compiles to a one-byte load into the zero register, `LDG.E.U8 RZ`, and the later loads hit L1 at the same 38 cycles as after an ordinary load.

Because it is a load, the address must be valid. The ISA requires at least one byte at the address to be valid and leaves anything else undefined. On GB200, an unmapped address raised an illegal-memory-access error, while the `CCTL` forms dropped the same address silently. Prefetch only addresses the kernel is about to read.

The L2 forms do what their names say: the loads hit L2 instead of DRAM. Moving operand tiles into L2 ahead of the TMA copies is [Item 58][l2-prefetch]; how many bytes L2 can then deliver to each SM is [Item 70][tile-bytes].

## Prefetch the tensor map once per CTA

A TMA copy reads its 128-byte tensor map before it moves any data. `prefetch.tensormap` (PTX ISA 8.0, sm_90 and later) fetches that descriptor, not the operand tile. It compiles to `UTMACCTL.PF` plus a few uniform instructions that form the addresses, once per CTA. Its cost is fixed, so its gain shrinks as the kernel gets longer: judge it on the short shapes, where a geomean over all shapes hides it.

## Two forms that change only the setup

**Direct eviction priority on bulk prefetches.** PTX ISA 9.4 lets `cp.async.bulk.prefetch` and `cp.async.bulk.prefetch.tensor` take `.L2::evict_last` directly, on family-specific targets sm_107f and later. The older way builds a 64-bit policy with `createpolicy` and passes it with `.L2::cache_hint`. On a Rubin GPU target, the direct form drops six uniform setup instructions and a uniform register pair, once per kernel. It is a different opcode (`.PM` instead of `.PF` with a policy operand); the ISA does not say whether the hardware treats the two differently, and neither form was timed. The compiler rejects the direct form for sm_100a and sm_103a.

**`ld.proxy::readonly`.** PTX ISA 9.4 (sm_90 and later) marks a load as read-only for the kernel's lifetime. With a warp-uniform address it becomes `LDCU`, a uniform load into a uniform register. With per-thread addresses it is a plain `LDG.E`, not the read-only path that `ld.global.nc` takes. `ldu` compiles to a plain `LDG.E` in both cases. None of these loads were timed.

```cuda
#include <cstdint>
#include <cuda.h>

// A real one-byte load: only for addresses the kernel will read.
__device__ __forceinline__ void prefetch_l1(const void* p) {
  asm volatile("prefetch.L1::32B.valid_addr [%0];" :: "l"(p) : "memory");
}
// Warp-uniform read of data that no thread writes during the kernel.
__device__ __forceinline__ uint32_t load_uniform_readonly(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.u32.proxy::readonly %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__global__ void consumer(const __grid_constant__ CUtensorMap tmap_a, const uint32_t* tile_counts,
                         const float* lut) {
  if (threadIdx.x == 0) asm volatile("prefetch.tensormap [%0];" :: "l"(&tmap_a) : "memory");
  prefetch_l1(lut + threadIdx.x * 8);  // one 32-byte sector per thread
  const uint32_t tiles = load_uniform_readonly(tile_counts + blockIdx.x);
  // ... TMA copies through tmap_a; per-thread reads of lut come later ...
}
```

## Evidence

**L1 fill probe, GB200.** One thread touches 64 lines 4,224 bytes apart in a zero-filled buffer, waits 200,000 cycles, then loads the lines as a dependent chain. One launch per form; the L2 range spans repeated runs. The SASS is the same for sm_90a, sm_100a, sm_103a and sm_107a; the L1 fill was measured on GB200 only.

| Before the loads | SASS | Loads hit | Cycles per load |
| --- | --- | --- | --- |
| Nothing, line only in DRAM | — | DRAM | ~860 |
| `prefetch.global.L1` or `prefetchu.L1` | `CCTL.E.PF1` | L2 | 290–490 |
| `prefetch.global.L2` or `prefetch.global.L2::evict_last` | `CCTL.E.PF2`, `CCTL.E.PML2` | L2 | 290–490 |
| `prefetch.global.L1::32B.valid_addr` | `LDG.E.U8 RZ` | L1 | 38 |
| An ordinary `ld.global` | `LDG` | L1 | 38 |

**Tensor-map prefetch, GB200.** BF16 decode attention: one query token, 64 query heads, 8 KV heads, head dimension 128, pseudo-random inputs. The kernel prefetches its Q, K and V tensor maps at CTA start. Removing the three prefetches, three interleaved runs per variant, on 11 shapes: batch 4 with 1,024 to 32,768 KV tokens, batch 1 with 1,024 to 4,096, batch 2 with 1,024 and 2,048.

| Shapes | Time without the prefetches |
| --- | --- |
| All 11 | +0.375% |
| Batch 4, 1,024 tokens | +1.97% |
| Batch 4, 8,192 to 32,768 tokens | within ±0.15% (noise) |

Both builds had 2,368 SASS instructions; the compiler reordered 746 lines. An instruction count cannot show this change, and the measured difference covers the reorder as well as the prefetches.

**Lowering only, not timed.** Bulk prefetch with evict-last priority:

| PTX | sm_100a and sm_103a | sm_107a |
| --- | --- | --- |
| `createpolicy.fractional.L2::evict_last.b64` with 1.0, then `.L2::cache_hint` | 6 uniform instructions, then `UBLKPF.L2` with a policy operand | 6 uniform instructions, then `UBLKL2CCTL.PF` with a policy operand |
| `cp.async.bulk.prefetch.L2.global.L2::evict_last` | rejected | `UBLKL2CCTL.PM`, no policy operand |

Loads, the same on sm_90a to sm_107a (sm_90a emits `ULDC` instead of `LDCU`):

| PTX | Warp-uniform address | Per-thread address |
| --- | --- | --- |
| `ld.global.nc` | `LDG.E.CONSTANT` | `LDG.E.CONSTANT` |
| `ld.global.u32.proxy::readonly` | `LDCU`, uniform register | `LDG.E` |
| `ldu.global` | `LDG.E` | `LDG.E` |

## When to use it

- **Warm L1** with `prefetch.L1::32B.valid_addr`, only for addresses that are certainly mapped; `prefetch.L1` and `prefetchu.L1` reached only L2 on GB200. How far ahead to issue it was not measured; the probe waited 200,000 cycles.
- **Prefetch the tensor maps** at CTA start in short kernels; judge it on the shortest shapes.
- **On a Rubin GPU target,** use the direct `.L2::evict_last` qualifier on bulk prefetches where it applies; it saves setup instructions, not memory traffic.
- **Use `.proxy::readonly`** for warp-uniform reads of immutable data, and keep `ld.global.nc` for per-thread reads.
- **Dump the SASS again** for each target: the same PTX became different opcodes on sm_100a and sm_107a.

## Things to remember

- **A hint does what its SASS does:** on GB200, `prefetch.L1` became `CCTL.E.PF1` and left L1 cold; only `.L1::32B.valid_addr` filled it.
- **The valid-address prefetch is a load:** it faulted on an unmapped address where the other prefetches were dropped.
- **Once-per-CTA hints pay only in short kernels:** the tensor-map prefetch was worth 1.97% at batch 4 with 1,024 tokens and nothing from 8,192 tokens up.

[l2-prefetch]: https://lpc0220.github.io/blog/l2-prefetch/
[tile-bytes]: https://lpc0220.github.io/blog/tile-bytes-budget/
