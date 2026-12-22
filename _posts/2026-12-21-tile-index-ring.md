---
layout: post
title: "Prefetch Tile Indices Through a Ring Sized to Its Readers"
author: "Pengcheng Li"
date: "2026-12-21"
description: "Why a persistent kernel should claim its next tiles before it needs them, a method for choosing the depth of the tile-index ring, and why the requests still need pacing."
series: "Effective GPU Kernel Programming · Item 38"
---

*Effective GPU Kernel Programming · Item 38*

## One slot puts the claim between tiles

In a persistent kernel ([item 148][persistent]), each tile starts with a tile index from a scheduler: an atomic counter or a cluster launch control (CLC) request ([item 40][clc]). One scheduler warp produces the indices, and every warp that needs one reads it: the load warp, the MMA warp, and the epilogue warps.

With a single slot, the scheduler can request the next index only after every reader has released the current one. The last reader, usually the epilogue, releases it only when its part of the tile is done. The load warp, which finished its loads long before, waits for the epilogue and then for the claim itself, a GMEM round trip or a CLC response, while the operand pipeline drains.

## A ring of tile indices

Give each index its own slot: the response (16 bytes for CLC, 4 for a counter), a full barrier that the request completes, and an empty barrier on which every reader arrives. The scheduler fills free slots ahead, and readers take them in order:

```cpp
// Scheduler warp, one lane: request i goes to slot i % DEPTH.
for (int i = 0; ; ++i) {
  int s = i % DEPTH;
  wait(empty_bar[s], ((i / DEPTH) & 1) ^ 1);   // every reader released slot s
  request_tile(response[s], full_bar[s]);       // atomic or try_cancel; completes full_bar[s]
}

// Every reader warp: the first tile is the CTA's own.
int tile = blockIdx.x;
for (int i = 0; tile >= 0; ++i) {
  process(tile);
  int s = i % DEPTH;
  wait(full_bar[s], (i / DEPTH) & 1);
  tile = read_tile(response[s]);                // -1 when no tile is left
  release(empty_bar[s]);
}
```

The scheduler's first `DEPTH` waits pass at once, because a new mbarrier counts as having completed the phase before phase 0. The scheduler warp also reads each response and stops requesting after the first one that reports no tile. With CLC, each reader also needs a proxy fence before its release ([item 40][clc]).

With depth d, the scheduler can run up to d tiles ahead of the slowest reader.

## How deep

Two things fill the ring:

- **Reader skew.** A slot is refilled only after its slowest reader releases it, and in a warp-specialized kernel the readers work on different tiles. With two accumulator buffers, the epilogue can still hold tile N while the MMA warp computes N + 1 and the load warp has moved on to N + 2: three slots in use at once.
- **Claim latency.** The request for a tile must go out at least one claim latency before the load warp needs it. When tiles are shorter than a claim, more requests must be in flight.

The method:

1. **Floor:** depth ≥ 1 + the number of tiles by which the fastest reader can lead the slowest. With A accumulator buffers, that is about 1 + A.
2. **Latency:** add ⌈claim latency ÷ shortest tile time⌉. Time a claim with timestamps in the scheduler warp, and take the shortest tile, not the average.
3. **Check the waits:** readers waiting on full barriers mean the ring is too shallow. If only the scheduler waits, on empty barriers, the ring is deep enough.
4. **Sweep:** try depths 2, 4, and 8 with interleaved A/B runs on the shortest-tile workload, and keep the smallest depth after which throughput stops rising.
5. **Define the depth once,** for the scheduler and for every reader.

## Pace the requests

A claimed tile belongs to the CTA that claimed it. A throttle limits how far the scheduler runs ahead: a two-slot barrier pair through which the load warp signals each tile it starts, and the scheduler requests a tile only after that signal. The ring then holds the tiles that its slow readers still need, plus a bounded number of claims ahead of the load warp.

Why the throttle helps is a hypothesis: without it, the scheduler fills every free slot at once, so each CTA holds several tiles it has not started. Near the end of the grid, some CTAs still hold unstarted tiles while others have run dry, the imbalance that dynamic scheduling was meant to remove.

## Evidence

BF16 variable-length causal attention forward on GB200, one-CTA MMA: 128 sequences of 29 to 291 tokens (14,046 in total), 32 query heads, 4 KV heads, head dimension 128. CLC hands out tiles, 16 warps read each tile index, and the S and O accumulators are double-buffered in TMEM.

| Ring depth | TFLOPS |
| --- | --- |
| 2 | ~209 |
| 4 | ~229 (+9%) |

Five runs each, with the throttle in place. By the method, two accumulator buffers give a floor of 3, and tiles of sequences as short as 29 tokens add latency slack.

Adding the throttle to the same kernel at depth 4 raised causal attention from 220 to 229 TFLOPS (+4%) and full attention from 382 to 407 (+6.5%).

**Depth mismatch.** The scheduler and the readers must use the same depth. On GB300, a refactor of the same kernel passed the depth to the wrong template parameter, so the scheduler warp used 2 slots and the other 15 warps used 4. With 2 slots, the scheduler wrote the third tile index into slot 0; with 4 slots, the readers looked for it in slot 2. The readers waited on slot 2 forever, and the scheduler, after refilling slots 0 and 1, waited for the readers to release slot 0 again. Every CTA that needed a third index from the ring hung. Passing the depth to the right parameter fixed it.

## When to use it

- **Use a ring of at least two slots** in any persistent kernel with a scheduler warp; one slot serializes the claim behind the slowest reader.
- **Size it by the method:** start at 1 + the accumulator buffers, add slack for short tiles, and measure.
- **Pace dynamic requests with a throttle** so that the ring does not claim tiles the CTA will not start soon.

## Things to remember

- **A ring deep enough for its readers lets the load warp start the next tile at once:** depth 4 beat depth 2 by 9% on short variable-length attention.
- **Pace the requests, and define the depth once:** a scheduler at depth 2 with readers at depth 4 deadlocked.

[persistent]: https://lpc0220.github.io/blog/persistent-kernels/
[clc]: https://lpc0220.github.io/blog/cluster-launch-control/
