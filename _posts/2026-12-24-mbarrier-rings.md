---
layout: post
title: "Build Pipelines from Full and Empty mbarrier Pairs, and Track Their Phases"
author: "Pengcheng Li"
date: "2026-12-24"
description: "How full and empty mbarriers with phase parity let a producer run ahead safely, why empty waits start at parity 1, how to advance a ring without division, and when one barrier should serve several producers."
series: "Effective GPU Kernel Programming · Item 75"
---

*Effective GPU Kernel Programming · Item 75*

## Two barriers per slot

A ring of D SMEM slots has two mbarriers per slot. The producer waits for `empty[s]`, fills slot s, and completes `full[s]`; a TMA producer arms `full[s]` with `mbarrier.arrive.expect_tx`, and the copy's bytes complete it. The consumer waits for `full[s]`, uses the slot, and arrives on `empty[s]`; an MMA warp does that with `tcgen05.commit`, which arrives when its MMAs have completed.

A wait names the phase it wants by its parity. The PTX ISA defines `mbarrier.try_wait.parity` only for the current phase, which is not complete, and the phase before it, which is. So parity tells apart two adjacent phases, no more. The pair keeps every barrier inside that window: the producer cannot complete `full[s]` again before the consumer has waited for it and released `empty[s]`. Each barrier stays at most one phase ahead of its waiter, while the producer runs up to D slots ahead. A named barrier (`bar.sync`, `bar.arrive`) only counts arrivals: it has no phase, holds one rendezvous at a time, and cannot tell which work item an arrival belongs to.

## Start the empty waits at parity 1

`mbarrier.init` puts a barrier in phase 0. A wait on parity 1 then names the phase before it, which counts as complete, and returns at once. So full barriers start at parity 0, and the consumer's first wait blocks until data lands. Empty barriers start at parity 1, and the producer's first D waits pass with no arrivals at init.

Do not also pre-arrive the empty barriers. That moves them to phase 1, where the producer's parity-1 wait blocks until the consumer releases a slot that was never filled. Starting a full barrier at parity 1 is worse, because nothing hangs: the consumer reads the slot before its data lands. A block-sparse attention backward kernel on GB200 hit both: a hang at the first fill, and output that varied from run to run.

## Carry a cursor instead of dividing

With a depth that is not a power of two, `t % D` and `(t / D) & 1` cost a multiply-high, a shift and a multiply-add per index; the GPU has no integer divide instruction. A cursor keeps the slot and the parity in two registers: add one to the slot, and at the wrap reset it and flip the parity. Expect clarity, not speed: in an attention decode kernel on GB200, the latency did not change. The cursor encodes a rule: every role advances it once per use of a slot, in the same order, over a ring of the same depth. In an attention forward kernel on GB200, one role took K + 1 slots of a 2-deep ring per work item and its partner K; it passed with one item per CTA and hung on the second. When a role skips uses or takes them out of order, compute the slot and parity from the use index instead.

## Give a joint condition one barrier

When a consumer needs several producers before it can start, give it one barrier whose arrive count is the number of producers. An attention decode kernel on GB200 (BF16, 64 query heads, 8 KV heads, head dimension 128) did this three times. Q and the first K tile in SMEM complete one barrier for the first QKᵀ MMA. The same barrier also counts four softmax warps' "the previous S has been read from TMEM", so one TMEM accumulator for S needs no double buffer. Each V tile and the softmax warps' P in SMEM complete one barrier for the PV MMA. The MMA warp waits once per tile and has no first-tile case.

A producer with nothing to do in a phase still owes its arrival while the consumer still waits: a phase is skipped by every role or by none. The Q warp loads Q once and then arrives with zero bytes on every later tile, or the barrier never reaches its count. It still waits on the empty barrier each time, or it would complete a phase the MMA warp has not reached. Likewise, a two-CTA attention kernel on GB200 hung when the second CTA of a pair, left without a tile on an odd tile count, skipped its arrivals. The fix runs a padded tile and skips only its store.

```cuda
constexpr int D = 3;                                     // ring depth; nothing below divides by it
struct Ring {                                            // slot and parity of this role's next use
  int slot; uint32_t parity;
  __device__ void advance() { if (++slot == D) { slot = 0; parity ^= 1; } }
};
__device__ void wait(uint32_t bar, uint32_t parity) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W; }"
               :: "r"(bar), "r"(parity) : "memory");
}

// full[s] counts 2 arrivals (Q warp, K warp); empty[s] counts 1 (the MMA commit).
// The K warp runs the same loop with K_BYTES and a K tile load on every tile.
if (warp == Q_WARP && lane == 0) {
  Ring r{0, 1};                                          // empty waits: a fresh barrier passes parity 1
  for (int t = 0; t < tiles; ++t, r.advance()) {
    wait(empty[r.slot], r.parity);                       // required even when no bytes follow
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(full[r.slot]), "r"(t == 0 ? Q_BYTES : 0) : "memory");
    if (t == 0) tma_load_2d(smem_q, tmap_q, 0, q_row, full[r.slot]);
  }
} else if (warp == MMA_WARP && lane == 0) {
  Ring r{0, 0};                                          // full waits: the first one must block
  for (int t = 0; t < tiles; ++t, r.advance()) {
    wait(full[r.slot], r.parity);                        // K tile t has landed, and Q when t == 0
    mma_qk(smem_q, smem_k[r.slot]);
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"(empty[r.slot]) : "memory");
  }
}
```

Fold only what the consumer needs together. In an FP4 GEMM on a Rubin GPU, each K block runs four MMAs over two A tiles and one B tile, and the first MMA needs only A tile 0 and B. A full barrier per A tile lets it start before A tile 1 lands, which beat one barrier for both (see Evidence).

## Never let a barrier lap a waiter

Matching the arrivals to the waits of each work item is not enough; each barrier must stay within one phase of each waiter. Load warps that skip loads can break this ([Item 53](https://lpc0220.github.io/blog/load-warps/)). Two more ways, both in a block-sparse attention backward kernel on GB200, which small tests missed; test with more work items than SMs, and with items that have no work:

- **One barrier and no release barrier.** Four warps signaled two steps while the MMA warp was descheduled, and the kernel hung at 32k tokens only. Give any producer that can run two steps ahead a full/empty pair.
- **Signals on work items with no work.** An MMA commit with nothing outstanding arrives at once, so the barrier completed a phase before a softmax warp reached a wait meant to pass on the previous phase. An item without work must touch none of the hand-off barriers, in any role.

## Evidence

**Cursor against modulo, attention decode on GB200,** batch 1, one query token, 3-deep K/V ring, modulo at four sites; latency in µs, averaged over 200 replays of a warmed-up CUDA graph, pseudo-random inputs:

| KV tokens | K/V tiles per CTA | Modulo | Cursor |
| --- | --- | --- | --- |
| 1,024 | 1 | 3.16 | 3.16 |
| 4,096 | 4 | 4.59 | 4.57 |
| 16,384 | 16 | 10.02 | 9.97 |
| 32,768 | 32 | 22.22 | 22.22 |

SASS went from 1,816 to 1,784 instructions; `IMAD.HI.U32` from 12 to 4, `SHF.R.U32.HI` from 11 to 3. In a compiled toy loop with D = 3 (no GPU run), both forms had the same instruction count: compare and select replace the division.

**Named barrier against mbarrier, attention forward on GB200,** one-CTA MMA, softmax-to-correction handshake, 8 sequences of 4,608 tokens, 32 heads, head dimension 128, constant inputs, 3 runs each:

| Handshake | Softmax throttle | TFLOPS |
| --- | --- | --- |
| Named barrier, one rendezvous | on | 1,855.4 |
| mbarrier pair, depth 1 | on | 1,748.7 (−5.8%) |
| mbarrier pair, depth 1 | off | 1,730.9 |
| mbarrier ring, depth 2 | off | 1,740.6 (+0.6%) |

The throttle, a deferred release in the softmax warps, works only at depth 1. A depth-2 ring needs mbarriers and gives up the throttle, so it lost 6.2% overall. In the two-CTA version of the kernel, the named barrier lost 120 to 148 TFLOPS instead. Before the protocol allowed at most one round of arrivals per barrier id, the named barrier also paired arrivals with the next work item's waits: at 128 sequences of 240 tokens, 32 query and 4 KV heads, integer-pattern inputs, 40% to 60% of runs gave wrong output; with mbarriers, 5 of 5 were correct.

**One full barrier per A tile, FP4 GEMM on a Rubin GPU,** two 256-row A tiles per cluster sharing B, against one full barrier for both, 9 sizes with M from 27,136 to 217,088, N from 2,048 to 16,384 and K of 65,536 or 131,072, 2 rounds each: +1.8% geometric mean with constant inputs (−0.4% to +3.5%), −0.05% with random inputs.

## When to use it

- **mbarrier pairs for every buffered hand-off:** TMA loads, MMA operands, accumulators, tile indices.
- **A named barrier for a depth-1 rendezvous** inside a CTA, when at most one round of arrivals can be outstanding per id. Measure it against the pair.
- **A cursor** when every role uses every slot in order; slot and parity from the use index when a role skips.
- **One barrier per joint condition,** and separate barriers when the consumer can start on part of it.

## Things to remember

- **Pair the barriers and start the waits right:** full at parity 0, empty at parity 1, no arrivals at init, and a cursor that flips the parity at the wrap.
- **Parity separates only two phases:** keep every barrier within one phase of its waiters, let every role or none skip a phase, and test with many work items per CTA.
- **Fold what the consumer needs together into one arrive count;** a producer with nothing to send still waits for the empty barrier and arrives with zero bytes.
