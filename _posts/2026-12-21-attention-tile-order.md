---
layout: post
title: "Order Attention Tiles So the Running CTAs Share K and V in L2"
author: "Pengcheng Li"
date: "2026-12-21"
description: "Why only L2 can reuse K and V across the query tiles of attention, Q tiles innermost for full masks, L2-sized head sections for causal masks, and why the order must stay static."
series: "Effective GPU Kernel Programming · Item 122"
---

*Effective GPU Kernel Programming · Item 122*

## Only L2 can reuse K and V

In attention forward, a work item is one Q tile of one sequence and KV head, and it streams that head's K and V: all of them for a full mask, up to the diagonal for a causal one. TMEM holds the accumulators of only the current Q tiles, and SMEM holds a few K and V tiles at a time, so the Q tiles of a head reuse its K and V only through L2.

One KV head's K and V take tokens × head dimension × 2 tensors × 2 bytes: 2.36 MB at 4,608 tokens with head dimension 128, and 38.7 MB at 75,600. About 150 work items run at once, one per SM, and what has to fit in L2 is the K and V of all of them. The running items are neighbors in the work order, so the order decides how many heads they cover.

## Full mask: Q tiles innermost

With the KV head innermost, consecutive items read different heads, and 150 running items cover many heads' K and V. With the Q tile innermost, consecutive items share a head:

```cpp
// item -> (sequence, KV head, Q tile); q_tiles = Q tiles per sequence and head.
int sequence = item / (kv_heads * q_tiles);
int rest     = item % (kv_heads * q_tiles);
int kv_head  = rest / q_tiles;
int q_tile   = rest % q_tiles;        // innermost: neighbors share K and V
```

## Causal mask: L2-sized head sections, heaviest first

Causal Q tiles differ in cost: the last Q tile of a sequence reads all of its K and V, and the first reads one K tile. Taking the heaviest tiles first balances the load, but with Q tiles innermost the running items then spread over many heads. Why they spread is a hypothesis: light tiles finish quickly and move the order forward, while heavy tiles of earlier heads are still running.

Group the (sequence, KV head) pairs into sections whose K and V fit in an L2 budget. Within a section, take the same Q tile across all its heads, heaviest Q tile first:

```cpp
// heads = sequences x KV heads; per_section = the largest power of 2 with
// per_section x (K and V bytes of one head) <= budget. The last section may be smaller.
int section = item / (per_section * q_tiles);
int rest    = item % (per_section * q_tiles);
int head    = section * per_section + rest % per_section;   // head innermost
int q_tile  = q_tiles - 1 - rest / per_section;             // heaviest first
```

All running items then read the K and V of one section. A budget of 100 MB, on GB200's L2 of about 126 MB, leaves room for Q, O, and other traffic.

## Keep the order static

A dynamic scheduler, such as cluster launch control ([item 40][clc]), hands each free CTA the next item it can claim, and the order in which CTAs free up scrambles the sections. With sections, a static order beat it; without them, the dynamic scheduler won.

## Evidence

BF16 attention forward on GB200, head dimension 128, 32 query heads, one-CTA MMA, persistent.

**Q tiles innermost, full mask,** 4 KV heads, cluster launch control, 3 to 5 runs each:

| Sequences × tokens | K and V of all heads | KV head innermost | Q tile innermost | Change |
| --- | --- | --- | --- | --- |
| 128 × 240 | 63 MB | ~910 | ~910 | 0 |
| 8 × 4,608 | 75 MB | ~1,609 | ~1,618 | +0.6% |
| 1 × 75,600 | 155 MB | ~1,357 | ~1,392 | +2.6% |

The order mattered only once K and V outgrew L2.

**Head sections, causal mask,** 8 sequences of 4,608 tokens, 32 KV heads:

| Order | Scheduler | TFLOPS |
| --- | --- | --- |
| Heaviest first, Q tile innermost | Cluster launch control | 1,487.1 |
| Sections, 50 MB budget | Cluster launch control | 1,505 |
| Sections, 100 MB budget | Cluster launch control | 1,526 |
| Sections, 100 MB budget | Static | 1,544.0 |

With 100 MB sections of 32 heads, DRAM reads fell from 1.52 to 1.32 GB, and the L2 hit rate rose from 58.5% to 62.4%. Interleaved three times, the static order measured 1,541.7–1,545.4 TFLOPS and cluster launch control 1,525.6–1,526.7. Before the sections, the sign was reversed: cluster launch control measured 1,496–1,499 and the static order 1,468.

## When to use it

- **When the K and V of all heads exceed L2.** Below that, the order changed nothing measurable.
- **Full mask: put Q tiles innermost.**
- **Causal mask: use L2-sized head sections, heaviest Q tile first,** and size the budget for the GPU's L2.
- **Keep the order static,** and measure: in causal attention with one KV head per query head, an earlier kernel lost about 6% with Q tiles innermost.

## Things to remember

- **About 150 running work items share L2;** the order decides how many heads' K and V they need.
- **Head sections gained 3.8% on causal attention with a static order,** and 2.6% under a dynamic scheduler.

[clc]: https://lpc0220.github.io/blog/cluster-launch-control/
