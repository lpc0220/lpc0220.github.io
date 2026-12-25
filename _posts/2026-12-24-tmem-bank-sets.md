---
layout: post
title: "Plan TMEM Loads by Lane Quadrant and Shape, Not by Distance from the MMA"
author: "Pengcheng Li"
date: "2026-12-24"
description: "Measured on GB200: a running MMA slowed TMEM loads on other columns by 2 to 5 percent, a 16-lane load shape moved the same bytes 2.3 times slower than a 32-lane shape, and two warps that read the same lane quadrant slowed each other by up to 1.6 times."
series: "Effective GPU Kernel Programming · Item 19"
---

*Effective GPU Kernel Programming · Item 19*

## Two clients share TMEM

On GB200, TMEM holds 512 columns by 128 lanes of 32-bit cells per CTA. In a pipelined kernel, two kinds of instructions use it at once:

- `tcgen05.mma` writes the accumulator D: one lane per row (all 128 lanes for M = 128), N columns.
- `tcgen05.ld` copies a block of TMEM into registers. Warp w of a warpgroup reaches only lanes 32·(w mod 4) to 32·(w mod 4) + 31, its lane quadrant, in any column.

With two 256-column accumulators ([Item 20](https://lpc0220.github.io/blog/tmem-release/)), the epilogue reads columns 0 to 255 while the MMA writes columns 256 to 511. Barriers keep the two off the same cells. Whether they still slow each other, the PTX ISA does not say. One model of TMEM holds that it is banked by column and that the MMA goes first, so a load can wait behind an MMA even on columns the MMA never writes. If that cost were large, buffers would be worth placing away from the MMA's columns.

A microbenchmark on GB200 measured that cost, and two other choices a kernel makes for its loads: the load shape, and which warps load at the same time.

## What to plan for

- **Column placement barely matters.** While the MMA wrote columns 256 to 511 back to back, loads of columns 0 to 255 took 2% to 5% longer, and the MMA kept its rate. Do not spend TMEM columns or a new layout to keep loads away from the MMA.
- **The load shape matters.** A `.32x32b.x16` load covers the warp's 32 lanes by 16 columns; a `.16x256b.x4` load covers 16 lanes by 32 columns. Both move 2 KiB into 16 registers per thread, and the 16-lane shape took 2.3 times as long. Use a 16-lane shape only when its register mapping is what the code needs: with `.16x256b`, each thread holds two adjacent columns of four rows, which suits a reduction down each column.
- **Warps that share a lane quadrant share it.** Warps w and w + 4 of a CTA reach the same lanes. Loading at the same time, they slowed each other by 1.07 to 1.58 times, while warps in different quadrants did not affect each other. Two warpgroups that drain TMEM at once, such as two softmax warpgroups reading S tiles of the same rows, meet this case: time the drain with both running.

## The code

The same 32 lanes by 8 columns, loaded with each shape. `taddr` is the warp's first lane, 32·(w mod 4), and column c. Both return 8 registers per thread.

```cuda
// One instruction: thread t gets the warp's lane t, columns c to c + 7.
__device__ __forceinline__ void load_32_lanes(uint32_t taddr, uint32_t (&v)[8]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 { %0, %1, %2, %3, %4, %5, %6, %7 }, [%8];"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]),
                 "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
               : "r"(taddr));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

// Two instructions, lane offsets 0 and 16: thread t gets columns c + 2*(t % 4) and c + 2*(t % 4) + 1
// of the warp's lanes t/4, t/4 + 8, t/4 + 16 and t/4 + 24.
__device__ __forceinline__ void load_16_lanes(uint32_t taddr, uint32_t (&v)[8]) {
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x1.b32 { %0, %1, %2, %3 }, [%4];"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(taddr));
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x1.b32 { %0, %1, %2, %3 }, [%4];"
               : "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]) : "r"(taddr + (16u << 16)));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
```

## Evidence

**The microbenchmark.** GB200, one CTA of 8 warps on one SM, all 512 TMEM columns allocated. Times are SM cycles from `clock64`, the median of 15 runs after one warmup; every spread is under 1%. Each loading warp issues its loads in batches (8 loads of 16 registers, or 32 loads of one or two registers) and starts a batch only after the previous one has landed, so the cycles per load include part of the load latency. The MMA is `tcgen05.mma.cta_group::1.kind::f16` with M = 128, N = 256, K = 16 and BF16 A and B in SMEM, issued back to back by one thread and accumulating into columns 256 to 511. The loaded columns are not initialized; A and B hold a fixed BF16 pattern.

**Loads under a running MMA.** Warps 0 to 3, one per lane quadrant, read columns 0 to 255 of all 128 lanes, 2 KiB per load:

| Shape | Cycles per load, alone | With the MMA | Change | Bytes per clock per SM, alone |
| --- | --- | --- | --- | --- |
| `.32x32b.x16` | 17.87 | 18.72 | +4.8% | 458 |
| `.16x256b.x4` | 41.74 | 42.62 | +2.1% | 196 |

The MMA took 128.09 cycles alone and 128.09 to 128.10 with either load looping on columns 0 to 255.

**Two warps on one lane quadrant.** Cycles per load of warp 0. Warp 4 reaches the same lanes; warp 1, the control, reaches other lanes:

| Warp 0 loads | Alone | With warp 4 | With warp 1 |
| --- | --- | --- | --- |
| `.32x32b.x1`, every fourth column | 5.62 | 8.76 (1.56×) | 5.62 (1.00×) |
| `.32x32b.x2`, every fourth column pair | 4.91 | 7.74 (1.58×) | 4.91 (1.00×) |
| `.32x32b.x16`, columns 0–255; the other warp 256–511 | 17.88 | 19.04 (1.07×) | 17.86 (1.00×) |

- For one- and two-column loads, which columns warp 4 read made no difference: offsets 0 to 3 from warp 0's columns, modulo 4, all gave 8.76 cycles. Warps 0 and 4 also share one SM sub-partition, which issues one warp instruction per clock, and each of these loads took two instructions (an address move and the load), so part of this slowdown is issue.
- The 16-column loads are not limited by issue. Two warps on disjoint column halves of one quadrant moved 214 bytes per clock together, against 229 for two warps in different quadrants.

**A shape swap in a kernel.** A BF16 attention kernel on GB200 (64 query heads sharing 8 KV heads, head dimension 128, one query token, batch 1) rescales its O accumulator in TMEM, 128 lanes by 8 columns, once per KV tile. Each warp loads its 32 lanes by 8 columns, scales them and stores them back. Replacing one `.32x32b.x8` load and store with two `.16x256b.x1` loads and stores, 3 interleaved runs each, microseconds:

| KV length | `.32x32b.x8` | Two `.16x256b.x1` | Change of the medians |
| --- | --- | --- | --- |
| 1,024 | 8.68, 8.75, 8.69 | 8.94, 8.97, 8.94 | +2.9% |
| 8,192 | 16.64, 16.52, 16.60 | 17.13, 17.15, 16.96 | +3.2% |

The same change moved each thread's values from one row to a column pair of four rows, so it measures instruction count and register layout together, not the load shape alone. The input pattern was not recorded.

## When to use it

- **Before placing TMEM buffers:** keep them where the kernel's logic wants them. A running MMA cost loads on other columns 2% to 5%.
- **For every `tcgen05.ld`:** use a 32-lane shape unless a 16-lane register mapping saves more work elsewhere.
- **When two warps of one lane quadrant load at the same time,** typically warps w and w + 4 of two warpgroups: time the drain with both running.

## Things to remember

- **A running MMA cost TMEM loads 2% to 5% on GB200,** on columns it did not write, and the loads did not slow the MMA.
- **A 32-lane shape moved the same 2 KiB 2.3 times faster than a 16-lane shape.**
- **Warps w and w + 4 share a lane quadrant:** loading at the same time, each ran 1.07 to 1.58 times slower; warps in different quadrants ran independently.
