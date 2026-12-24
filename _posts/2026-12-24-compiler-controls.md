---
layout: post
title: "Keep Producer Loops Rolled and Bound Epilogue Unrolling"
author: "Pengcheng Li"
date: "2026-12-24"
description: "How unroll directives and stage-address arithmetic change the code each warp role runs: rolled runtime loops in the load warp, a bounded unroll for TMEM drains, and stage addresses measured both ways."
series: "Effective GPU Kernel Programming · Item 93"
---

*Effective GPU Kernel Programming · Item 93*

## The compiler schedules each role on its own

A warp-specialized kernel gives each role its own loop: a load warp that issues copies, an MMA warp that issues products, and compute warps that drain TMEM. The compiler unrolls and schedules each loop without knowing which warp paces the pipeline. Three source-level choices change what it works with: the unroll factor of runtime loops, the unroll factor of drains, and how a stage address is formed. None changes the algorithm. Each changed instruction counts, spills or time in a measured kernel.

## Keep runtime producer loops rolled

A load warp's loop body is short: wait for a free stage, issue the TMA copies, move to the next stage. The trip count depends on the problem size, so the compiler may unroll the loop and add a remainder loop for the leftover iterations. Each copy of the body repeats the wait, the address setup and the copy issue.

`#pragma unroll 1` keeps one copy. In a decode attention kernel on GB200, deleting that one line from the load warp's KV loop added 216 SASS instructions (2,664 to 2,880), and all 11 shapes that use this kernel got slower. The reported register count stayed at 128. With `setmaxnreg`, that number is the count at entry, not the load warp's own budget of 56. The recorded explanation is the extra code on the warp that must stay ahead of the MMA; instruction-cache misses were not measured. Loops with a compile-time trip count are different. In a later build of the same kernel, the MMA-issue, TMA-subtile and mask loops under `#pragma unroll` compiled to the same SASS as the hand-written sequence: 2,655 instructions and 64 MMA issues either way. Unroll those freely.

## Bound the unroll of TMEM drains

A drain reads the accumulator from TMEM in chunks, scales it and stores it to SMEM. Each `tcgen05.ld.32x32b.x16` fills 16 registers per thread. The PTX ISA orders a use of a destination register after its load with no wait; `tcgen05.wait::ld` is needed only before TMEM accesses that must not race the load. So nothing in the ISA keeps the loads of a fully unrolled drain apart.

In a block-sparse attention kernel on GB300, the warps that rescale and store the output ran at 80 registers and drained 128 FP32 columns in 8 such loads. Fully unrolled, they spilled three barrier phase bits; one was reloaded on every KV tile. The recorded explanation: the compiler starts the TMEM loads as early as it can and spills the coldest values to make room.

More registers did not fix it. At a budget of 88, the peak live count rose from 72 to 78 and the spills grew. Edits that freed registers in that role also made the spills larger. `#pragma unroll 4` bounded how many loads the compiler could start early: the peak live count fell to 63 and the role spilled nothing. Unrolling by 1 or 2 gave the same stack size as 4. Chunk width is a separate lever: [Item 20](https://lpc0220.github.io/blog/tmem-release/) sizes one load to the registers, while the unroll factor bounds how many loads are in flight. Moving registers between roles is [Item 86](https://lpc0220.github.io/blog/register-donation/).

## Compute stage addresses, then measure

A table of per-stage SMEM addresses indexed by a runtime stage lands in local memory, so each use is a load. `base + stage * STAGE_BYTES` replaces the load with integer arithmetic, a multiply-add or a shift-add. That is a trade, not a saving. In dense attention on GB200, removing the table made a one-CTA-MMA kernel 0.6% and 1.1% faster. The same edit made a two-CTA-MMA kernel 0.4% slower. Its stack went from 48 bytes to 0 and its register count did not change. Its six 64-bit local loads sat in the load warp, behind TMA waits. A SASS diff showed instructions moved in code that was not edited: around the MMA issues and in the softmax exponent loop. Keep whichever form measures faster on each kernel. The sketch below shows all three choices, with 128 FP32 accumulator columns per thread:

```cuda
#include <cstdint>
constexpr int      STAGES      = 4;
constexpr uint32_t STAGE_BYTES = 32 * 1024;
__device__ void load_kv_tile(uint32_t smem_dst, int tile, int stage);  // wait for the stage, issue TMA
__device__ __forceinline__ void tmem_load_16(uint32_t taddr, uint32_t (&r)[16]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
               "{ %0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15 }, [%16];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]),
                 "=r"(r[6]), "=r"(r[7]), "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]),
                 "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
               : "r"(taddr));
}
__device__ void produce(uint32_t kv_base, int num_kv_tiles) {
  int stage = 0;
  #pragma unroll 1  // runtime trip count: one copy of the body
  for (int t = 0; t < num_kv_tiles; ++t) {
    load_kv_tile(kv_base + stage * STAGE_BYTES, t, stage);  // base plus stride, no table
    stage = (stage + 1 == STAGES) ? 0 : stage + 1;
  }
}
__device__ void drain(uint32_t o_tmem, float scale, float* out_row) {
  #pragma unroll 4  // 8 loads of 16 columns, at most 4 per unrolled body
  for (int c = 0; c < 128; c += 16) {
    uint32_t r[16];
    tmem_load_16(o_tmem + c, r);
    #pragma unroll
    for (int j = 0; j < 16; ++j) out_row[c + j] = __uint_as_float(r[j]) * scale;
  }
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");  // before TMEM goes back to the MMA
}
```

## Evidence

**Producer loop, decode attention on GB200:** one query token, 64 query heads sharing 8 KV heads, head dim 128, BF16, pseudo-random inputs, partial results merged within a cluster. Time in µs; the number of runs was not recorded:

| Batch | KV tokens | `unroll 1` | Unrolled | Change |
| --- | --- | --- | --- | --- |
| 1 | 4,096 | 5.74 | 5.85 | +1.9% |
| 2 | 2,048 | 5.47 | 5.61 | +2.6% |
| 4 | 1,024 | 5.46 | 5.56 | +1.8% |
| 4 | 2,048 | 5.83 | 5.96 | +2.2% |
| 4 | 4,096 | 7.70 | 7.87 | +2.2% |

All 11 shapes run with this kernel were slower. An unchanged kernel ran in the same session and drifted by +0.2% to +0.9%, so part of each change above is drift.

**Drain unroll, block-sparse attention forward on GB300:** 64-token blocks, 128 registers per thread at entry, output-correction warps at 80 unless stated. Static counts from the SASS:

| Drain | Stack bytes | Spill loads and stores, correction warps | Peak live, correction warps |
| --- | --- | --- | --- |
| Fully unrolled | 16 | 12 | 72 |
| Fully unrolled, budget 88 | 24 | 17 | 78 |
| Unrolled 4 | 8 | 0 | 63 |

The remaining 8 bytes belonged to another role. The GB300 build went from 5,672 to 5,344 instructions; the GB200 build went from 16 stack bytes to 0. Edits that freed correction-warp registers instead left 24 to 32 bytes. Throughput on GB300, with 1 sequence, 8 heads, head dim 128, 25% of blocks selected, random normal inputs, 4,096 to 524,288 tokens and 2 passes, moved by −1.6% to +1.1%: flat within noise.

**Stage addresses, dense attention forward on GB200:** 8 sequences of 4,608 tokens, 32 query heads, head dim 128, BF16, constant inputs, TFLOPS:

| Kernel | KV heads | Address table | Base + stride | Change |
| --- | --- | --- | --- | --- |
| One-CTA MMA | 4 | 1,808.7 | 1,820.2 | +0.6% |
| One-CTA MMA | 32 | 1,734.0 | 1,753.7 | +1.1% |
| Two-CTA MMA | 32 | 1,959.1 | 1,950.9 | −0.4% |

The two-CTA row is the mean of 3 interleaved pairs, each arm within ±0.1 TFLOPS; the one-CTA run count was not recorded, and why that kernel gained was not isolated. In a block-sparse attention kernel on GB200, the same edit was neutral with 64-token blocks and took the local loads from 9 to 0 with 128-token blocks.

## When to use it

- **Every producer or scheduler loop with a runtime trip count:** write `#pragma unroll 1` and keep it. To see an effect near 1%, run an unchanged kernel in the same session as a drift control.
- **Loops with a compile-time trip count:** unroll fully; it cost nothing over hand-written code.
- **A drain that spills when fully unrolled:** count spills and peak live per role, and bound the unroll before raising the budget.
- **A stage-address table in local memory:** try base plus stride, measure it on each kernel, and keep the winner.
- **Lookahead metadata:** loading it early, into its final registers, is the worked example in [Profiling GPU Kernels](https://lpc0220.github.io/blog/profiling-gpu-kernels/).

## Things to remember

- **Runtime-bound producer loops stay rolled:** without `#pragma unroll 1`, a decode load warp gained 216 instructions and all 11 shapes got slower, with the register count unchanged.
- **Bound the drain before buying registers:** unroll 4 removed all 12 spill loads and stores of the correction warps on GB300; a larger budget spilled more.
- **Recomputing an address is a trade:** base plus stride gained 0.6–1.1% in one attention kernel and lost 0.4% in another.
