---
layout: post
title: "Budget a Load Warp in Iterations, Not Bytes"
author: "Pengcheng Li"
date: "2026-12-22"
description: "What limits a TMA load warp, why faster MMAs make it the bottleneck, when one load warp is enough, and how to split the loads between two."
series: "Effective GPU Kernel Programming · Item 53"
---

*Effective GPU Kernel Programming · Item 53*

## What a load warp spends

For each stage, a load warp waits for the stage's empty barrier, arms the full barrier with the bytes to expect, and issues the TMA copies. Call that one iteration. Its cost barely depends on the size of the copies: on a Rubin GPU, one warp did about 10 to 11 iterations per microsecond whether each copy was 8 KiB or 16 KiB, and two warps did 18.5 to 20.4. Extra copies in the same iteration cost only their bytes: from one 8 KiB copy to three, the time to the last arrival grew from 222 to 285 ns.

So the budget is iterations per stage, and it is set by how long a stage lasts:

> iterations per stage ≤ stage time × about 10 per microsecond

## Faster MMAs shorten the stage

A stage lasts as long as the MMAs that consume it. On Rubin, NVFP4 MMAs do 62,277 FLOPs per clock per SM in their two-CTA form, against 32,768 on GB200, so the same loads have about half the time. A K block of a Rubin GEMM that computes two 256-row tiles per cluster took about 237 ns: room for 2 iterations.

GB200 shows both sides. With 128-column tiles and one ring for A and B, one load warp was enough. With 256-column tiles and separate rings for A and B, one thread issued four copies and two prefetches per 254 ns stage, and the MMA warp still waited 65 to 72 ns per stage for data.

## First, fold the copies

Copies that become possible at the same moment belong in one iteration, on one barrier. On Rubin, moving A and its scales into one transfer let one load warp match two: 28,450.5 against 28,522.4 TFLOPS.

## Then split the loads between two warps

- **By operand.** One warp owns the A ring (A and its scales), the other the B ring (B and its scales). Each waits only on its own ring's barriers, so the A warp can skip A when the next tile reuses the A already in SMEM. Both warps walk the same tile list on their own.
- **By K step.** With stages of one K step, one warp loads the even K steps and the other the odd ones, A and B together. Each stage keeps one full and one empty barrier, so the MMA warp still waits and commits once per stage. Packed A and B made each copy cover whole 128-byte lines, which made this layout work.

Bound how far each warp can run ahead of the MMA. A warp that skips loads can reach a barrier one phase too early: with a 2-deep tile-end barrier ring on GB200, the A warp refilled the A ring under a running MMA, and it took an 8-deep ring and a bounded look-ahead to fix it.

## Count the MMA warp too

The MMA warp spends iterations as well: a wait per full barrier and a commit per empty barrier. On Rubin, with three full and two empty barriers per stage of one K step, the MMA warp became the limit: 8,950 TFLOPS against 11,790 with one full and one empty barrier per stage.

## Evidence

**NVFP4 GEMM on GB200, 256-column tiles,** one load warp against two split by operand, TFLOPS:

| M × N × K | One warp | Two warps | Change |
| --- | --- | --- | --- |
| 30,720 × 4,096 × 8,192 | 8,297 | 8,544 | +3.0% |
| 30,720 × 5,120 × 2,048 | 7,014 | 7,288 | +3.9% |
| 14,080 × 5,120 × 2,048 | 6,653 | 7,155 | +7.5% |
| 61,440 × 16,384 × 4,096 | 8,858 | 8,942 | +0.9% |
| 61,440 × 4,096 × 4,096 | 8,236 | 8,287 | +0.6% |

With 128-column tiles and one ring, two warps with split barriers lost 3 to 9 points of peak.

**NVFP4 GEMM on Rubin, two 256-row tiles per cluster sharing B,** one load warp against two split by operand, nine sizes, 4 order-balanced pairs each:

| Inputs | Geometric mean | Range | Sizes faster |
| --- | --- | --- | --- |
| Constant (clock at its maximum) | +7.9% | +1.9% to +14.9% | 9 of 9 |
| Random (at the power limit) | +0.3% | −3.4% to +3.6% | 5 of 9 |

**Split by K step on Rubin,** stages of one K step with packed A and B, against stages of two K steps split by operand: +2.2% (M 54,272, N 4,096) and +3.3% (M 4,096, N 54,272), constant inputs, K 32,768, 3 runs each.

**TMA issue rate on Rubin,** one SM loading from L2, 8 KiB copies, one copy per iteration: 10.2 per microsecond with one warp, 20.4 with two, 30.6 with three.

## When to use it

- **One load warp** while the iterations per stage fit the budget. That was the case for GB200's 128-column NVFP4 GEMM.
- **Fold copies first:** copies that become possible together go in one iteration.
- **Two load warps** when the budget still runs out: split by operand when A and B have their own rings or one of them is often skipped, and by K step when stages are one K step with one barrier pair.
- **Recount on each new GPU:** a faster MMA shortens every stage.

## Things to remember

- **A load warp spends iterations, not bytes:** about 10 per microsecond on Rubin, with extra copies in an iteration nearly free.
- **Faster MMAs make the load warp the limit:** two warps gained up to 7.5% on GB200 with 256-column tiles and 7.9% on average on Rubin.
- **Split by operand or by K step, and bound how far each warp runs ahead.**
