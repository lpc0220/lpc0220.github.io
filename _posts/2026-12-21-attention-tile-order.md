---
layout: post
title: "Order Attention Tiles So the Running CTAs Share K and V in L2"
author: "Pengcheng Li"
date: "2026-12-21"
description: "Why only L2 can reuse K and V across the query tiles of attention, and why to go head by head."
series: "Effective GPU Kernel Programming · Item 122"
---

*Effective GPU Kernel Programming · Item 122*

## Only L2 can reuse K and V

In attention forward, a work item is one Q tile of one sequence and KV head, and it streams that head's K and V: all of them for a full mask, up to the diagonal for a causal one. TMEM holds the accumulators of only the current Q tiles, and SMEM holds a few K and V tiles at a time, so the Q tiles of a head reuse its K and V only through L2.

One KV head's K and V take tokens × head dimension × 2 tensors × 2 bytes: 2.36 MB at 4,608 tokens with head dimension 128, and 38.7 MB at 75,600. About 150 work items run at once, one per SM, and what has to fit in L2 is the K and V of all of them. The running items are neighbors in the work order, so the order decides how many heads they cover.

## Two ways to walk the work items

A work item has three coordinates: sequence, KV head, and Q tile. The order walks them like nested loops, and the innermost loop is the coordinate that changes from one item to the next. With 3 heads of 4 Q tiles each:

- **Head by head** (the Q tile changes fastest): h0q0, h0q1, h0q2, h0q3, h1q0, h1q1, …
- **Tile by tile** (the head changes fastest): h0q0, h1q0, h2q0, h0q1, h1q1, …

The 150 running items are 150 consecutive positions. Head by head, they cover one head, or a few when a head has fewer than 150 Q tiles, so they share its K and V. Tile by tile, they cover every head, and all of their K and V compete for L2.

## Go head by head

```cpp
// item -> (sequence, KV head, Q tile); q_tiles = Q tiles per sequence and head.
int sequence = item / (kv_heads * q_tiles);
int rest     = item % (kv_heads * q_tiles);
int kv_head  = rest / q_tiles;
int q_tile   = rest % q_tiles;        // changes fastest: neighbors share K and V
```

## Evidence

BF16 attention forward on GB200, head dimension 128, 32 query heads, one-CTA MMA, persistent.

**Head by head vs tile by tile, full mask,** 4 KV heads, cluster launch control, 3 to 5 runs each:

| Sequences × tokens | K and V of all heads | Tile by tile | Head by head | Change |
| --- | --- | --- | --- | --- |
| 128 × 240 | 63 MB | ~910 | ~910 | 0 |
| 8 × 4,608 | 75 MB | ~1,609 | ~1,618 | +0.6% |
| 1 × 75,600 | 155 MB | ~1,357 | ~1,392 | +2.6% |

The order mattered only once K and V outgrew L2.

## When to use it

- **Go head by head once the K and V of all heads exceed L2.** Below that, the order changed nothing measurable.

## Things to remember

- **Only L2 reuses K and V across Q tiles,** and the work order decides how many heads the running CTAs cover.
- **Going head by head, each head's Q tiles reuse its K and V from L2;** it gained 2.6% once K and V outgrew L2.
