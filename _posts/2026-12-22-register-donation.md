---
layout: post
title: "Give Registers to the Warps That Need Them, One Sub-Partition at a Time"
author: "Pengcheng Li"
date: "2026-12-22"
description: "How setmaxnreg moves registers from light warp roles to heavy ones, why the budgets must balance in each SM sub-partition rather than across the CTA, and when it pays."
series: "Effective GPU Kernel Programming · Item 86"
---

*Effective GPU Kernel Programming · Item 86*

## Registers are split evenly at launch

A warp-specialized kernel starts every warp with the same register count: the SM's 65,536 registers divided by the threads of the CTA, 128 for 512 threads. The roles need very different amounts. A load or MMA warp issues a few instructions per stage and needs few registers. A softmax or epilogue warp holds a tile of values and spills to the stack at 128.

`setmaxnreg` changes a warp's register count while the kernel runs. `.dec` gives registers back; `.inc` waits until enough are free and takes them. The operand is the new count per thread, a multiple of 8 from 24 to 256.

## Balance each sub-partition, not the CTA

An SM has four sub-partitions with 16,384 registers each, and warp w runs on sub-partition w mod 4. The PTX ISA describes one register pool per CTA, but measurements on GB200 and Rubin GPUs show that registers move only between warps on the same sub-partition. A 16-warp CTA at 128 registers gives each sub-partition 4 × 128 = 512 registers per thread, and the four warps there must fit in them:

> for each sub-partition s: sum of the budgets of warps with w mod 4 = s ≤ (warps on s) × entry count

A CTA total that fits is not enough. When one sub-partition asks for more than it has, its `.inc` waits forever and the kernel hangs.

## The recipe

1. **Fix the count at entry.** Compile with `__launch_bounds__(threads, 1)` or `__maxnreg__(count)`; both gave 128 registers and identical SASS. With `__launch_bounds__(threads)` alone, ptxas cannot tell the count at entry and ignores `setmaxnreg` with a warning.
2. **Put `setmaxnreg` first in each role's branch, and end each branch with its own return.** In one attention backward kernel, the roles' code merged again after the branches, and the compiler gave it a 144-byte stack frame.
3. **Run every `.dec`, unconditionally.** `.inc` compiles to a retry loop, so a donor that skips its `.dec` stalls the receivers. A warp with no work still has to exist and give its registers back.
4. **Keep each instruction within the entry count.** The compiler checks each instruction against the count at entry, not the raised one. A 128-column TMEM load needed 146 registers and did not compile at an entry count of 128, even in a branch raised to 152; four 32-column loads compiled.

The ISA also requires all warps of a warpgroup to execute the same `setmaxnreg`, so the example keeps one budget per warpgroup:

```cuda
template <int N> __device__ __forceinline__ void reg_dec() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(N) : "memory");
}
template <int N> __device__ __forceinline__ void reg_inc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(N) : "memory");
}

// 16 warps x 32 threads: 65,536 / 512 = 128 registers per thread at entry.
// Sub-partition s holds warps s and s+4 (softmax), s+8 (correction), s+12: 192 + 192 + 80 + 48 = 512.
__global__ void __launch_bounds__(512, 1) attention_forward(Params p) {
  const int warp = threadIdx.x / 32;
  setup(p);  // barriers, TMEM allocation, __syncthreads()
  if (warp < 8)  { reg_inc<192>(); softmax(p, warp);    return; }
  if (warp < 12) { reg_dec<80>();  correction(p, warp); return; }
  reg_dec<48>();
  if (warp == 12)      mma(p);
  else if (warp == 13) epilogue(p);
  else if (warp == 14) load(p);
  else                 schedule(p);
}
```

## Evidence

**Attention forward on GB200,** 8 sequences of 4,608 tokens, constant inputs, softmax reading 64 columns of scores at a time. Both splits fill each sub-partition to exactly 512:

| Softmax / correction / other warps | TFLOPS | Stack loads and stores in the SASS |
| --- | --- | --- |
| 176 / 88 / 72 | 1,579.7 | 272 |
| 192 / 80 / 48 | 1,840.5 (+16.5%) | 186 |

**Over-subscribing one sub-partition hangs.** Same kernel, 32 heads, 3 runs each:

| Correction | MMA warp | Softmax | Sub-partition 0 | CTA total | Result, TFLOPS |
| --- | --- | --- | --- | --- | --- |
| 80 | 48 | 192 | 512 | 2,048 | 1,856 |
| 64 | 48 | 200 | 512 | 2,048 | 1,842 |
| 64 | 64 | 192 | 512 | 2,000 | 1,795 |
| 64 | 96 | 192 | 544 | 2,032 | hangs |

The CTA total of the last row fits, but sub-partition 0 does not. The two other valid splits were slower: more registers helped neither the softmax nor the MMA warp.

**Which warps can take released registers, Rubin.** A test CTA of 12 warps at 168 registers; one warp drops to 24 and two warps rise to 232:

| Warp that drops to 24 | Warps that rise to 232 | Result |
| --- | --- | --- |
| 0 | 4 and 8 | runs |
| 0 | 5 and 9 | hangs |
| 1 | 5 and 9 | runs |
| 1 | 4 and 8 | hangs |
| 2 | 6 and 10 | runs |
| 2 | 7 and 11 | hangs |

**The idle warp is load-bearing.** A 16-warp attention backward kernel on GB200 had a warp with no work that only dropped to 24. Without it, the 15-warp CTA deadlocked, even after the budgets were cut to leave slack in the CTA total. Sub-partition 3 had lost a warp: its pool fell from 512 to 384, while its three other warps asked for 152 + 136 + 136 = 424.

**NVFP4 GEMM on Rubin,** M 54,272, N 4,096, K 32,768, constant inputs, 12 warps at 168 registers, eight of them epilogue warps:

| Epilogue warps | TFLOPS |
| --- | --- |
| 168 (no increase) | 25,994 |
| 216, MMA warp down to 72 | 26,747 (+2.9%) |
| 232, MMA warp down to 40 | 27,462 (+5.6%) |

At 216, the compiler spilled around the TMEM reads of the epilogue. In one build, stack stores went from 1 to 7, and the MMA warp's wait for a free accumulator went from 0.43 to 1.05 µs.

**No spills, no gain.** A Hopper FP16 GEMM moved its consumer warps from 168 to 232 registers and its producer to 40: 734 TFLOPS before and after. At 168 the consumers had not spilled.

## When to use it

- **When a heavy role spills at the entry count** while light roles hold registers they do not use. Count the spills first.
- **Sum each sub-partition,** not just the CTA, and keep the warp count a multiple of 4, idle donors included.
- **Raise a budget until the spills on the critical path are gone,** then stop: in the attention kernel, more registers beyond that were slower.

## Things to remember

- **Registers move only between warps with the same w mod 4.** Balance each SM sub-partition; an over-subscribed one hangs.
- **Set each budget first in its role's branch, run every `.dec`, and keep warps that exist only to donate.**
- **It pays only where a role spills:** +16.5% for attention forward on GB200, +5.6% for an NVFP4 GEMM on Rubin, nothing for a Hopper GEMM without spills.
