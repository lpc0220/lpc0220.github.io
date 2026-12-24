---
layout: post
title: "Release TMEM Right After Its Last Read"
author: "Pengcheng Li"
date: "2026-12-22"
description: "How to double-buffer Blackwell accumulators in TMEM, release each one as soon as its last load lands, overlap two when they do not fit, and overlay a consumed tile without racing a sibling warp."
series: "Effective GPU Kernel Programming · Item 20"
---

*Effective GPU Kernel Programming · Item 20*

## TMEM is the tightest buffer

TMEM has 512 columns of 128 lanes of 32 bits per SM. One 256-column FP32 accumulator takes half of it, and two take all of it. On a Rubin GPU, `tcgen05.alloc.exclusive` can take 576 columns. Each warp reads only its own 32 lanes: warp w reaches lanes 32·(w mod 4) to 32·(w mod 4) + 31.

So the MMA can start a tile only in columns the epilogue has finished reading. The earlier the epilogue gives columns back, the sooner the MMA can run.

## Two banks, each released after its last load

With two accumulator banks, the MMA fills one while the epilogue drains the other. The MMA warp commits each finished bank to a full barrier; the epilogue warps arrive on the bank's empty barrier when they are done with it. Done means when the last TMEM load has landed, not when the converted values are in GMEM: conversion and stores use only registers and SMEM.

```cuda
// Epilogue warp: drain bank b, then release it before converting and storing.
mbar_wait(acc_full[b], phase);
asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
uint32_t v[2][64];
const uint32_t lane_base = (32u * (warp % 4)) << 16;
tmem_load_32x32b_x64(v[0], tmem_base + lane_base + b * 256 + 0);
tmem_load_32x32b_x64(v[1], tmem_base + lane_base + b * 256 + 64);
asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");      // the loads have landed
asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(acc_empty[b]) : "memory");
convert_and_store(v);                                              // registers and SMEM only
```

`tcgen05.wait::ld` before the arrive is required. TMEM loads are asynchronous. Without the wait, the SASS of an attention kernel showed the arrive with no dependency on the loads before it, so the MMA could overwrite columns still being read. It worked only because the loads usually finished first.

Releasing early pays only when the epilogue holds a bank longer than the MMA takes for the other one. In an FP4 GEMM on GB200 with K = 2,048, the epilogue held a bank for about 1.3 µs against 1.0 µs of MMA per tile; releasing it after the loads raised two shapes by about 3 points of peak and left the rest flat. In an MMA-bound BF16 GEMM, the same change moved nothing by more than 0.4%. The cost is registers: the strip stays in registers until it is stored.

## When two banks do not fit, overlap them

An FP4 GEMM on GB200 with 256-column tiles needs 2 × 256 columns of accumulators and 48 more for scales: more than 512. Overlapping the banks makes room. Bank 0 takes columns 0–255 and bank 1 takes 192–447, so they share 64 columns. The epilogue reads the shared window first and releases it on a barrier of its own, then drains the rest. Every MMA of the next tile writes the window, so the MMA warp waits for that barrier before its first MMA.

A 48-column window was exact but 10% slower. The window needs its own barrier: reusing the bank's barrier let the next tile write the window before it was drained. On Rubin, the 576-column allocation leaves room for two separate banks; removing the overlap, together with a revised epilogue, gained 0.5% to 3.9%.

## Overlay a consumed tile within your own columns

Attention's backward pass computes an FP32 tile in TMEM, turns it into BF16, and feeds it back to the next MMA as the A operand. The BF16 values can overwrite the FP32 tile in place, in half the columns. In one kernel, 8 warps read the 128-column tile: each warp its 32 lanes and half the columns. Warp half 1 packed into columns 32–63, which warp half 0 still had to read. It held only while about 200 cycles of exponentials kept the stores late; a fast path without them corrupted the gradients.

The fix is to pack inside one's own read range: warp half h writes columns 64·h to 64·h + 31, which it has already read itself. The register dependency orders the store after the load, and no barrier is needed. A barrier between the warps was correct too, but 65% to 68% slower.

After the packed stores, `tcgen05.wait::st` must come before the arrive that lets the MMA read them. `tcgen05.fence::before_thread_sync` only orders, and it compiled to no instruction. Without the wait, an attention forward kernel with busy-waiting barriers failed 10 of 10 stress runs; with it, 12 of 12 passed.

## Drain in chunks that fit the registers

A drain that loads a whole strip at once can spill. In an attention backward kernel with 480 threads and at most 136 registers per thread, loading a 64-column tile at once held more than 128 registers and spilled 176 bytes per thread. Two 32-column chunks needed about 96 registers and spilled 96 bytes, and the kernel ran 15% faster at 8,192 tokens and 23% faster at 32,768.

## Evidence

**Early release, FP4 GEMM on GB200,** 256 × 128 two-CTA tiles, constant inputs, % of peak:

| M × N × K | Release after the stores | Release after the loads |
| --- | --- | --- |
| 30,720 × 5,120 × 2,048 | 66.4 | 69.8 |
| 14,080 × 5,120 × 2,048 | 64.1 | 67.0 |

**Early release, BF16 GEMM on GB200,** six shapes with K of 2,048 or 4,096, where the MMA is the limit: all within 0.4%.

**Separate banks instead of overlapped ones, FP4 GEMM on Rubin,** M 30,976, N 4,096, 256-column tiles, together with a revised epilogue, 2 runs in opposite orders:

| K | Random inputs | Constant inputs |
| --- | --- | --- |
| 2,048 | +1.4% | +3.9% |
| 4,096 | +0.5% | +0.9% |

**Overlay, attention backward on GB200,** block-sparse, 8 heads of 128, 25% of blocks, at 8,192 and 32,768 tokens: a barrier between the warps cost 65% and 68%; packing inside each warp's read range cost nothing.

**Chunked drain,** same kernel: +15% at 8,192 tokens and +23% at 32,768. The 32,768-token result varied by about 9% between runs, and the +23% is at its high end.

## When to use it

- **Release a bank right after its last `tcgen05.wait::ld`,** when the epilogue paces the MMA: short K, or a slow store path.
- **Overlap banks only when TMEM runs out,** with a separate barrier for the shared window, drained first.
- **Overlay in place only within columns the writing warp has read,** and wait for the stores before signaling the MMA.
- **Size TMEM loads by the registers,** not by the largest load shape.

## Things to remember

- **The epilogue owns a bank until its last load lands,** not until its output is stored: +3 points of peak on GB200 at K = 2,048.
- **`tcgen05.wait::ld` before releasing, `tcgen05.wait::st` before publishing.** Without them, correctness rests on timing.
- **A warp overlays only what it has read itself;** a barrier instead cost 65% or more.
