---
layout: post
title: "Order Attention Tiles So the Running CTAs Share K and V in L2"
author: "Pengcheng Li"
date: "2026-12-21"
description: "Why only L2 can reuse K and V across the query tiles of attention, why to go head by head, and why causal masks need head sections to balance the load."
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

## Full mask: go head by head

```cpp
// item -> (sequence, KV head, Q tile); q_tiles = Q tiles per sequence and head.
int sequence = item / (kv_heads * q_tiles);
int rest     = item % (kv_heads * q_tiles);
int kv_head  = rest / q_tiles;
int q_tile   = rest % q_tiles;        // changes fastest: neighbors share K and V
```

## Causal mask: balance the load across heads

Causal Q tiles differ in cost. With 256-row Q tiles and 128-row K tiles at 4,608 tokens, a head has 18 Q tiles, and Q tile q reads 2(q + 1) K tiles: from 2 to 36. A persistent kernel takes the heaviest tiles first, so the light ones fill the end. There are two ways to do it:

- **Head by head, heaviest first:** each head's Q tiles from heaviest to lightest, then the next head.
- **Head sections, tile by tile:** group the (sequence, KV head) pairs into sections whose K and V fit in an L2 budget. Within a section, take the heaviest Q tile of every head, then the next heaviest of every head, and so on.

```cpp
// heads = sequences x KV heads; per_section = the largest power of 2 with
// per_section x (K and V bytes of one head) <= budget. The last section may be smaller.
int section = item / (per_section * q_tiles);
int rest    = item % (per_section * q_tiles);
int head    = section * per_section + rest % per_section;   // changes fastest
int q_tile  = q_tiles - 1 - rest / per_section;             // heaviest first
```

A budget of 100 MB, on GB200's L2 of about 126 MB, leaves room for Q, O, and other traffic.

Both orders reuse each head's K and V from L2. They differ in load balance: head by head is heaviest first only within a head, so the whole order repeats 36, 34, …, 2 K tiles once per head.

- **Static order:** CTA c takes items c, c + 152, c + 304, … on GB200's 152 SMs. Since 152 = 8 × 18 + 8, each step moves the Q tile index by 8 modulo 18, so a CTA only ever gets even or only odd Q tiles. Half the CTAs average 20 K tiles per item and the other half 18, and the first half sets the finish time.
- **Dynamic order:** the last 152 items to start span the last eight or nine heads, and each of those heads begins with a 36-K-tile item. The CTAs that take them finish late while the others sit idle.

Sections are heaviest first across all 32 heads of a section, so the last items of the last section are its lightest. The L2 budget only caps the section size: a section that outgrew L2 would lose the reuse.

## Static or dynamic

A dynamic scheduler, such as cluster launch control ([item 40][clc]), balances the load by itself, so it rescued head by head. With sections, the static order beat it by about 1%.

## Evidence

BF16 attention forward on GB200, head dimension 128, 32 query heads, one-CTA MMA, persistent.

**Head by head vs tile by tile, full mask,** 4 KV heads, cluster launch control, 3 to 5 runs each:

| Sequences × tokens | K and V of all heads | Tile by tile | Head by head | Change |
| --- | --- | --- | --- | --- |
| 128 × 240 | 63 MB | ~910 | ~910 | 0 |
| 8 × 4,608 | 75 MB | ~1,609 | ~1,618 | +0.6% |
| 1 × 75,600 | 155 MB | ~1,357 | ~1,392 | +2.6% |

The order mattered only once K and V outgrew L2.

**Causal mask,** 8 sequences of 4,608 tokens, 32 KV heads, so a 100 MB section holds 32 heads (75 MB):

| Order | Static | Cluster launch control |
| --- | --- | --- |
| Head by head, heaviest first | 1,468 | 1,487–1,499 |
| Sections of 100 MB, tile by tile | 1,542–1,545 | 1,526–1,527 |

Counting K tiles per CTA, with each item costing its K tiles, gives the load of the busiest CTA against the average of 576:

| Order | Static | Dynamic |
| --- | --- | --- |
| Head by head, heaviest first | 644 | 598 |
| Sections of 100 MB, tile by tile | 610 | 578 |
| Predicted gain of sections | +5.6% | +3.5% |
| Measured gain of sections | +5.2% | +1.8% to +2.6% |

The count predicts the static gain, and the measured dynamic gain is somewhat smaller. It compares orders under one scheduler; it leaves out per-item costs, so it does not compare static with dynamic.

## When to use it

- **Full mask: go head by head** once the K and V of all heads exceed L2. Below that, the order changed nothing measurable.
- **Causal mask: use head sections that fit in L2.** Head by head leaves heavy tiles at the end; in causal attention with one KV head per query head, an earlier kernel also lost about 6% going head by head.
- **Measure static against dynamic scheduling** for each order.

## Things to remember

- **Going head by head, each head's Q tiles reuse its K and V from L2;** it gained 2.6% once K and V outgrew L2.
- **For causal attention, order heaviest first across many heads, not within each head.** Sections gained 5.2% over head by head, which the K-tile count per CTA predicts.

[clc]: https://lpc0220.github.io/blog/cluster-launch-control/
