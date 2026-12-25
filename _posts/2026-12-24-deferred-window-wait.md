---
layout: post
title: "Place a Wait Right Before the Write It Guards"
author: "Pengcheng Li"
date: "2026-12-24"
description: "Why the MMA warp of an FP4 GEMM with overlapping TMEM accumulators should check its operand barriers and copy its scale factors before it waits for the shared columns, and when that move pays."
series: "Effective GPU Kernel Programming · Item 14"
---

*Effective GPU Kernel Programming · Item 14*

## One wait, one write

An FP4 GEMM on GB200 computes 256 × 256 output tiles with a pair of CTAs. Each CTA holds a 128 × 256 FP32 accumulator in TMEM: 256 columns. Two accumulators, so that the epilogue drains one while the MMA fills the other, plus 48 columns of scale factors need 560 columns, and TMEM has 512. So the two banks overlap ([Item 20](https://lpc0220.github.io/blog/tmem-release/)): bank 0 takes columns 0–255, bank 1 takes 192–447, and the scales take 448–495. Columns 192–255 belong to both banks.

The first MMA of a tile overwrites all 256 columns of its bank ([Item 9](https://lpc0220.github.io/blog/first-mma-overwrite/)), the shared 64 included. So the first MMA of tile t must wait until the epilogue has read tile t − 1 out of those columns. The epilogue reads them first, waits for the loads, and arrives on a barrier of their own, the window barrier. The MMA warp waits on it once per tile.

That wait guards one thing: the MMA's write to the accumulator. Before its first MMA, the MMA warp has other work for the tile's first K block that never touches columns 0–447. It waits on the full barriers that say A and B are in SMEM, and it copies the block's scale factors from SMEM to TMEM columns 448–471 with six `tcgen05.cp`.

## Wait last for what arrives last

Before the change, the MMA warp did this for each tile:

1. wait until its own bank is empty (the epilogue drained it two tiles earlier);
2. wait for the window;
3. wait for A and B of the first K block;
4. issue the six scale copies;
5. issue the first MMA.

The change moved step 2 between steps 4 and 5. Waits on independent barriers overlap in time in any order: a barrier that has already completed passes at once. The order decides what runs between the last event to arrive and the first MMA. When the window arrives last, every instruction after its wait adds to every tile. And the window wait was large: in an earlier version of the kernel on M 30,720 × N 2,048 × K 4,096, an instrumented build had the MMA warp waiting 358 ns per tile for it after its own bank was free, out of a 4,586 ns tile. A probe that skipped the wait (wrong results) ran 3.0 points of peak faster. Before the change, the release of the window was followed by two barrier checks and six copy issues before the first MMA could go; after it, by nothing. The epilogue drains as long as before; only the MMA warp's own preparation leaves the path from the release to the first MMA.

## Move only work that is ready

The moved work must not wait for anything that arrives later than the window. Moving the second K block's scale copies ahead as well needed that block's full barriers first; the warp stalled on them when it could have issued the first MMAs, and the kernel lost about 0.3 points of peak.

The move can pay only where the MMA warp paces the kernel. At K = 2,048 the 256-column configurations gained only 0.1% to 0.6%. With 128-column tiles at that K, the epilogue is the slower side ([Item 20](https://lpc0220.github.io/blog/tmem-release/)), and moving the bank-empty wait the same way was flat on three shapes with N = 5,120.

## The code

```cuda
// Spin until the barrier has completed the phase with this parity.
__device__ __forceinline__ void wait_parity(uint32_t bar, uint32_t parity) {
  asm volatile("{\n\t.reg .pred p;\n\tWAIT:\n\t"
               "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
               "@!p bra WAIT;\n\t}" :: "r"(bar), "r"(parity) : "memory");
}

// FP4 MMA with UE8M0 scales in TMEM, issued for the CTA pair; accumulate = 0 overwrites D.
__device__ __forceinline__ void mma_fp4(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc,
                                        uint32_t sfa, uint32_t sfb, uint32_t accumulate) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
               "tcgen05.mma.cta_group::2.kind::mxf4.block_scale.scale_vec::2X "
               "[%0], %1, %2, %3, [%4], [%5], p;\n\t}"
               :: "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(sfa), "r"(sfb), "r"(accumulate) : "memory");
}

// MMA thread of the leader CTA, first K block of tile t (SMEM stage s).
const uint32_t acc = tmem + 192 * (t & 1);              // bank 0: columns 0-255; bank 1: 192-447
wait_parity(bank_empty[t & 1], bank_parity);            // tile t-2 has left this bank
wait_parity(full_a[s], phase_a);                        // A and B of this K block are in SMEM
wait_parity(full_b[s], phase_b);
for (int i = 0; i < 6; ++i)                             // scale factors: SMEM -> TMEM columns 448-471
  asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;"
               :: "r"(tmem + sf_col[i]), "l"(sf_desc[i]) : "memory");
wait_parity(window_free, (t + 1) & 1);                  // moved here: tile t-1 has read columns 192-255
asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
for (int k = 0; k < 4; ++k)                             // K = 64 each; the first MMA overwrites
  mma_fp4(acc, a_desc[s] + 2 * k, b_desc[s] + 2 * k, idesc[k & 1],
          tmem + sfa_col[k], tmem + sfb_col[k], k != 0);
```

The parity (t + 1) & 1 lets tile 0 pass on the fresh barrier. The epilogue side is the PTX ISA's pattern for handing TMEM to another thread: `tcgen05.ld`, `tcgen05.wait::ld`, `tcgen05.fence::before_thread_sync`, then the arrive. Lane 0 of each of the four epilogue warps in both CTAs arrives on the leader CTA's barrier: 8 arrivals.

## Evidence

**FP4 GEMM on GB200, M 30,720 × N 2,048 × K 4,096,** 256 × 256 tiles unless noted, constant inputs (every A and B element 4.0, scales in a fixed pattern), one run per configuration of 100 launches after 10 warm-ups, % of the 10,000 TFLOPS FP4 peak:

| Configuration | Before | After |
| --- | --- | --- |
| A ring of 7 stages, B ring of 5 (fastest before) | 83.5 | 84.7 |
| A ring of 8 stages, B ring of 4 (fastest after; not in the first run) | — | 84.9 |
| 256 × 128 tiles, no shared window (fastest) | 69.0 | 69.0 |

The headline, 83.5 to 84.9 for the fastest configuration, was measured in the same step as the switch to the (8, 4) ring split, and the two effects were not separated there. The first row separates them in part: same ring split, only the moved wait. The 256 × 256 "after" numbers also include fewer arrivals on the window barrier (8 instead of 256 epilogue threads), which measured flat on its own.

**Same two runs, 26 shapes** with M from 14,080 to 122,880, median change per configuration:

| K | 256 × 128 tiles (no window) | 256 × 256 tiles | 256 × 256, A ring 4, B ring 7, A reused across tiles |
| --- | --- | --- | --- |
| 2,048 | 0.0% | +0.3% | −1.3% |
| 4,096 | 0.0% | +1.4% | −1.4% |
| 8,192 | 0.0% | +0.5% | −1.0% |
| 16,384 | 0.0% | +0.3% | −0.6% |

At K = 4,096, single configurations without the window moved by −1.7% to +1.1% between the runs, while all 40 other 256 × 256 configurations gained 0.2% to 2.4%. The configuration with a 4-stage A ring, a 7-stage B ring and a tile order that reuses A from SMEM across consecutive tiles was slower on 22 of 24 shapes, by up to 1.9%; it was never the fastest configuration, and the cause was not investigated.

**Separate banks on a Rubin GPU.** There `tcgen05.alloc.exclusive` can take 576 columns: two 256-column banks and the scales fit side by side, and the window and its wait disappear. [Item 20](https://lpc0220.github.io/blog/tmem-release/) gives that measurement; a revised epilogue came in the same change.

## When to use it

- **A wait that guards one instruction,** such as the first write to a reused or shared TMEM or SMEM range: put it directly before that instruction, after the work that does not touch the range.
- **Move only work that is ready by then:** barrier checks that usually pass and copies whose sources are in place. Work that waits for a later event moves the stall instead of hiding it.
- **Where the waiting warp paces the kernel:** short tiles whose MMA warp waits for the epilogue at every tile boundary. Expect little when the other side is the bottleneck or when long K amortizes the wait.
- **Re-tune and measure every configuration after the move:** the (8, 4) ring split became the fastest, and the configuration with a 4-stage A ring and a 7-stage B ring lost.
- **If capacity allows, remove the shared range instead,** as the 576-column allocation does on Rubin.

## Things to remember

- **A wait belongs right before the instruction it protects:** the window guards only the MMA's write, so the operand checks and scale copies go first; +1.4% median at K = 4,096 on GB200.
- **Only ready work moves ahead of a wait:** moving the second K block's copies too needed that block's barriers and lost 0.3 points.
- **It pays once per tile, and only where the MMA warp waits:** +1.4% at K = 4,096, +0.3% at K = 16,384, and +0.3% at K = 2,048.
