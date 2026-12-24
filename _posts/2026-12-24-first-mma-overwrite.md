---
layout: post
title: "Let the First MMA of Each Tile Overwrite the Accumulator"
author: "Pengcheng Li"
date: "2026-12-24"
description: "How the enable-input-d predicate of tcgen05.mma replaces a TMEM clear, why it resets on every tile, why attention can then skip its first output rescale, and what to do with a tile that has no K blocks."
series: "Effective GPU Kernel Programming · Item 9"
---

*Effective GPU Kernel Programming · Item 9*

## The first MMA can be the clear

`tcgen05.mma` computes D = A·B + D, with D in TMEM. After `idesc` (and an optional lane mask) it takes a predicate, `enable-input-d`. When the predicate is false, the instruction computes D = A·B and ignores what D held:

```
tcgen05.mma.cta_group::1.kind::f16 [d-tmem], a-desc, b-desc, idesc, enable-input-d;
```

A tile's K loop issues one MMA per K step of 16 BF16 elements. Set the predicate false for the first of them and true for the rest, and the first MMA initializes the accumulator. A separate clear costs a TMEM store of zeros from every thread that owns a row, a wait for those stores, and a thread sync before the MMA may start: for a 128 × 128 FP32 tile, 64 KiB written for nothing. Hopper's `wgmma.mma_async` has the same operand, `scale-d`.

## Reset the flag on every tile

A persistent CTA computes many tiles and usually reuses two TMEM accumulators in turn, so a buffer still holds the tile before last. "First" means the first MMA of this tile, not of this CTA. Compute the flag from the tile's own K-block and K-step indices, inside the tile loop. A flag set once before the loop and turned on after the first MMA is right for one tile; inside a tile loop, every later tile adds to old values.

Each accumulator has its own first MMA. In attention, S = Q·Kᵀ is a new tile for every KV block, so its first MMA overwrites every time. O spans the whole KV loop, so only the first KV block's first MMA overwrites. An attention backward kernel on GB200 got this wrong in its first version. It recomputes the score tiles Sᵀ and dPᵀ for each group of four 64-row query blocks, while dK and dV accumulate across groups. It left accumulate on for Sᵀ and dPᵀ across groups; they must overwrite at each group's first MMA.

Watch peeled loops. A software-pipelined attention loop issued P·V for KV blocks 0 to n − 2 inside the loop and the last one after it. With n = 1, the P·V after the loop is also the first, so its flag is `n != 1 || step != 0`.

## In attention, skip the first rescale too

Online softmax rescales O by α = exp2(m_old − m_new) before each P·V. Before the first KV block there is no O: m_old is −∞ and α is 0. With a cleared O, the first rescale loads zeros, multiplies them by 0 and stores zeros back: 64 KiB read and 64 KiB written in TMEM for a 128 × 128 FP32 tile. With the first P·V in overwrite mode, the rescale would read stale values that the P·V discards anyway. Skip it.

Keep the barrier protocol whole. The correction role still takes the first block's α and releases its slot, or the barrier is primed once before the loop. Only the TMEM load, the multiply and the store go away.

## A tile with no K blocks never writes

If a tile has zero K blocks, no MMA runs and its accumulator keeps the previous tile's values. A clear used to hide that; with overwrite, the epilogue would read stale data. Decide such tiles before the MMA path: skip the tile and write its output directly.

Attention backward on GB200 accumulates dK and dV for each KV block over the query blocks that selected it. With block-sparse selection, some KV blocks have none: 164 of 512 in one test. The kernel skips them entirely: no MMA, no TMEM read, no barrier. A persistent version that still ran its hand-off barriers on empty items deadlocked. The zeros come instead from the epilogue warps, stored from SMEM, or from a small kernel that runs before. The test fills the outputs with 0xFF bytes first, so a missed row reads as NaN rather than as a small error.

## The code

```cuda
// One thread of the MMA warp. Two 128 x 256 FP32 accumulators in TMEM, used by alternate tiles.
__device__ __forceinline__ void mma_f16(uint32_t d_tmem, uint64_t a_desc, uint64_t b_desc,
                                        uint32_t idesc, uint32_t accumulate) {
  asm volatile("{\n\t"
               ".reg .pred p;\n\t"
               "setp.ne.b32 p, %4, 0;\n\t"
               "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t"
               "}" :: "r"(d_tmem), "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(accumulate) : "memory");
}

for (int tile = blockIdx.x, t = 0; tile < num_tiles; tile += gridDim.x, ++t) {
  const uint32_t d_tmem = tmem_base + (t & 1) * 256;
  wait_accumulator_empty(t & 1);                          // the epilogue has drained this buffer
  for (int kb = 0; kb < k_blocks; ++kb) {                 // tiles with k_blocks == 0 never get here
    const int s = kb % STAGES;
    wait_stage_full(s);
    for (int k = 0; k < 4; ++k) {                         // K = 16 per step; descriptors advance 32 bytes
      const uint32_t accumulate = (kb != 0) || (k != 0);  // false once per tile: D = A*B
      mma_f16(d_tmem, a_desc[s] + 2 * k, b_desc[s] + 2 * k, idesc, accumulate);
    }
    commit_stage_empty(s);
  }
  commit_accumulator_full(t & 1);
}
```

## Evidence

**Skip only the first rescale** (O still cleared), BF16 attention forward on GB200: 32 query heads, 4 KV heads, head dimension 128, 128-row query tiles, 128-key KV blocks. Each CTA loops over the 8 query heads that share a KV head and clears its TMEM O for each one. Random inputs (a fixed pattern in [−1, 1)), mean of 5 launches, one run per version, TFLOPS:

| Sequences | Mask | Before | After | Change |
| --- | --- | --- | --- | --- |
| 128 × 240 tokens | full | 250.6 | 250.6 | 0 |
| 128 × 128 tokens | causal | 85.9 | 90.1 | +4.9% |
| 128 of 32 to 291 tokens (mean 168) | causal | 80.7 | 83.8 | +3.8% |

At 128 causal tokens each query tile has one KV block, so its only rescale was the one skipped. The kernel's log attributes the unchanged full-mask case to the rescale already overlapping other work there; that was not measured separately.

**Drop the clear and the first rescale together**, another BF16 attention forward kernel on GB200: one 128-row query tile per CTA, four warps, no warp specialization, same heads and head dimension, 128-key KV blocks. Random inputs, mean of 20 launches, one run per version, TFLOPS:

| Sequences | Mask | Before | After | Change |
| --- | --- | --- | --- | --- |
| 128 × 240 tokens | full | 284.0 | 282.7 | −0.5% |
| 128 of 29 to 291 tokens (mean 110) | causal | 66.5 | 68.0 | +2.3% |

**Drop only the clear:** a third attention kernel recorded no change beyond run-to-run noise (4 sequences, head dimension 64).

**The flag costs nothing.** In a GB200 FP16 grouped GEMM (4 experts, M 896 to 1,152, N 4,096, K 7,168), setting the flag once per tile instead of computing it for each MMA changed throughput by 0%. Compiled for GB200, the flag becomes a predicate operand of the MMA instruction itself: in the code above, 3 of the 28 MMAs take it at run time and the other 25 get a constant true.

No GEMM measured a clear against overwrite: the GEMMs used overwrite from the start.

## When to use it

- **Every `tcgen05.mma` accumulator:** GEMM tiles, attention S tiles (every KV block) and O tiles (first KV block only).
- **In attention, also drop the first rescale.** It pays on short sequences, where a query tile has one or two KV blocks; on 240-token full-mask sequences it measured 0 and −0.5%.
- **Write zeros explicitly** only for outputs that no MMA produces: tiles with no K blocks.

## Things to remember

- **The flag belongs to the tile:** derive it from the tile's own K-block and K-step indices, never from a CTA-wide "first" variable.
- **The first P·V writes O, so the first rescale is dead work:** skipping it gained 3.8% and 4.9% on short causal sequences on GB200, and nothing at 240 full-mask tokens.
- **A tile with no K blocks never writes its accumulator:** skip it before the MMA and write its output directly.
