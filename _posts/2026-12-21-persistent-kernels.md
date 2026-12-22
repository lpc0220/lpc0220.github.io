---
layout: post
title: "Make a Kernel Persistent Only When Cross-Tile Overlap Repays It"
author: "Pengcheng Li"
date: "2026-12-21"
description: "What a persistent tile loop buys over one CTA per tile, what it costs, and measured cases where it gained 3.4% and lost up to 8.9%."
series: "Effective GPU Kernel Programming · Item 148"
---

*Effective GPU Kernel Programming · Item 148*

## Two ways to launch a tiled kernel

A non-persistent kernel launches one CTA, or one cluster, per output tile. Each CTA sets up, computes its tile, stores it, and exits, and the hardware starts the next queued CTA on the SM it frees. A persistent kernel launches about as many CTAs as fit on the GPU at once, and each one loops over many tiles.

| | Non-persistent | Persistent |
| --- | --- | --- |
| CTAs launched | One per tile | About one per SM |
| Setup: barrier initialization, TMEM allocation | Once per tile | Once per CTA |
| Next tile's MMAs during this tile's epilogue | Only from another CTA resident on the SM | Yes, once the kernel is built for it |
| Load balance and preemption | From the hardware, between CTAs | Load balance needs a dynamic scheduler; preemption needs CLC ([item 40][clc]) |
| State carried across tiles | None | Pipeline phases, tile index, scheduler state |
| Hand-offs between tiles | None | A barrier for every buffer the next tile reuses |

## The overlap needs more than a loop

While a tile's epilogue drains the accumulator from TMEM, converts it, and stores it, the tensor cores idle unless the next tile's MMAs are already running. A persistent CTA can supply those MMAs, but only when three conditions hold:

1. **The accumulator is double-buffered in TMEM,** so the MMAs of the next tile write one buffer while the epilogue reads the current tile from the other.
2. **Each role runs its own loop.** The load, MMA, epilogue, and scheduler warps each iterate over tiles at their own pace, synchronized per buffer by mbarriers. A loop shared by all warps puts every warp on the same tile at its top, so the MMA warp cannot start the next tile while the epilogue is still on this one.
3. **Pipeline phases continue across tiles,** so the next tile's loads take the next free SMEM stage instead of restarting at stage 0.

## What persistence costs

- **State carried across tiles.** The phase of every pipeline barrier, the tile index, and the scheduler's cursors stay in registers for the whole kernel. Under register pressure, they spill.
- **Hand-offs between tiles.** Every buffer the next tile reuses (operand stages, the accumulator, epilogue staging) needs a release from its last reader in this tile. A non-persistent CTA simply exits.
- **Load balance.** A static tile order (`tile += number of CTAs`) cannot rebalance uneven tiles, while a non-persistent launch gets balance from the hardware.

## Evidence

**Overlap, dense GEMM.** FP16 GEMM on GB200, CUDA 12.9: M = 4,864, N = 4,096, K = 7,168. A two-CTA cluster computes each 256 × 256 output tile, so the 152 SMs hold 76 clusters at a time, and the problem has 304 tiles. The non-persistent launch therefore runs in exactly four full waves, with no partly idle last wave to penalize it. The persistent forms launch only the 76 clusters that fit, and each takes its next tile from an atomic counter.

| Form | TFLOPS | vs non-persistent |
| --- | --- | --- |
| Non-persistent: one cluster per tile | 1,566 | — |
| Persistent, one loop shared by all warps; five variants adding per-warp barriers and a second accumulator | 1,546–1,569 | −1.3% to +0.2% |
| Persistent, an independent loop per role, two accumulators | 1,620 | +3.4% |

Persistence beat the non-persistent launch only in its last form. All values come from one record; later sessions measured that form at 1,637–1,666 TFLOPS.

Why only the last form gains:

- **Non-persistent.** Each SM runs four tiles one after another, and each goes through setup, mainloop, epilogue, and exit. The tensor cores idle through every epilogue and the start of the next CTA.
- **Persistent, one shared loop.** The launches are gone, but every warp waits at the top of the loop until all warps have finished the previous tile. The MMA warp therefore cannot start the next tile until the epilogue has drained this one, so the tensor cores still idle through every epilogue. A second accumulator does not help while the MMA warp has to wait anyway.
- **Persistent, an independent loop per role.** The MMA warp computes the next tile into the second accumulator while the epilogue warps drain this tile from the first. The tensor cores idle only before the first tile and after the last.

The ladder measures the gain; that the epilogue overlap causes it is an inference from the kernel's structure, not a measured timeline.

**Cost, block-sparse attention backward.** BF16 on GB200, CUDA 13.0: one sequence, 8 heads, head dimension 128, 128-token blocks, each query block attending to a random quarter of the key blocks. A work item is one key block of one head with the query blocks that selected it, so items cost about the same. Four-way interleaved runs, mean of two passes.

| Tokens | Non-persistent (TFLOPS) | Static persistent (TFLOPS) | CLC persistent (TFLOPS) |
| --- | --- | --- | --- |
| 4,096 | 557.4 | 537.5 (−3.6%) | 498.7 (−10.5%) |
| 8,192 | 859.4 | 782.5 (−8.9%) | 796.5 (−7.3%) |
| 32,768 | 1,322.6 | 1,224.6 (−7.4%) | 1,284.2 (−2.9%) |
| 131,072 | 1,096.1 | 1,044.7 (−4.7%) | 1,066.5 (−2.7%) |
| 524,288 | 896.2 | 858.2 (−4.2%) | 881.5 (−1.6%) |

The persistent builds also compile larger: 2,720 (static) and 3,024 (CLC) SASS instructions against 2,072, 43 and 35 spill loads against 4, and 80 bytes of stack against 8. The explanation recorded with the measurement, a hypothesis: with equal items there is no imbalance to recover, and the persistent forms pay the hand-offs between items and the register pressure of the loop.

## When to use it

- **Go persistent for the overlap,** when the epilogue is a large share of a tile's time and the kernel will get a double-buffered accumulator, an independent loop per role, and continuous pipeline phases.
- **Stay non-persistent when items cost the same and registers are tight:** the hardware balances and preempts, and no state crosses tiles.
- **Once persistent, choose the scheduler** for uneven tiles ([item 40][clc]).

## Things to remember

- **Persistence pays through cross-tile overlap, not through the loop:** a dense GEMM gained 3.4% only when each role got its own loop.
- **A non-persistent launch gets load balance, preemption, and stateless code for free:** with equal-cost items, it beat static persistence by 3.6–8.9%.

[clc]: https://lpc0220.github.io/blog/cluster-launch-control/
