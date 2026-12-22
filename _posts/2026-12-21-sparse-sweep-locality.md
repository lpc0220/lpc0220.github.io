---
layout: post
title: "Keep Block-Sparse CTAs at the Same Point of Their Sweeps"
author: "Pengcheng Li"
date: "2026-12-21"
description: "Why block-sparse attention loses L2 reuse at long sequences, and four ways to keep the CTAs running at once on the same blocks: sorted lists, ordered work items, SM-sized waves, and pacing."
series: "Effective GPU Kernel Programming · Item 121"
---

*Effective GPU Kernel Programming · Item 121*

## Where the reuse comes from

In block-sparse attention, each query block attends to its own list of selected KV blocks. In the forward pass, a CTA takes a query block and sweeps the K and V blocks on its list. In the backward pass, with KV blocks as the work items, a CTA takes a KV block and sweeps the query blocks that selected it, reading Q and dO and accumulating dQ.

One head's K and V take S × head dimension × 2 tensors × 2 bytes: 16 MiB at 32,768 tokens with head dimension 128, and 256 MiB at 524,288, about twice the L2. While they fit, each block comes from DRAM about once, whatever the order. Once they do not, a block is reused only if another CTA reads it while it is still in L2.

About 150 CTAs run at once, one per SM. When every list is sorted in ascending order, CTAs at the same fraction of their sweeps read blocks from the same region of the sequence, and they share those blocks in L2. CTAs at different fractions do not. Each technique below keeps the running CTAs at the same fraction.

## 1. Sort each list

Visit each query block's selected KV blocks in ascending order. The result does not depend on the order, apart from floating-point rounding, and the sort belongs where the lists are made, at selection time.

## 2. Order the work items so neighbors sweep together

In the backward pass, a KV block's list of query blocks has its own length. Two CTAs that start together, one with a list twice as long as the other, are soon at different fractions of their sweeps, so their Q and dO reads and dQ updates fall in different regions.

Order the work items of each head by list length, in bins, and within a bin by the midpoint of the list. Alternate the midpoint direction from bin to bin, so that the last item of one bin and the first of the next sit in the same region:

```cpp
// One permutation of the KV work items per head; count[i] = list length,
// mid[i] = the list's middle query block.
std::stable_sort(items.begin(), items.end(), [&](int a, int b) {
  int bin_a = count[a] / BIN, bin_b = count[b] / BIN;   // BIN = 8 or 12 entries
  if (bin_a != bin_b) return bin_a < bin_b;
  return (bin_a & 1) ? mid[a] > mid[b] : mid[a] < mid[b];
});
```

## 3. Launch the order in SM-sized waves

A dynamic scheduler, such as an atomic counter or cluster launch control ([item 40][clc]), gives the next item to whichever CTA asks first. Fast CTAs run ahead in the order, and the running set spreads over several regions. Launch the ordered items one SM count at a time instead: each launch runs one item per SM, all from the same part of the order.

## 4. Pace the CTAs

CTAs that start together stay together only through L2: a CTA ahead of the others misses and slows down, and one behind hits and catches up. Differences in per-SM speed, the move to the next head, and occasional slow items push them apart; once they are spread out, every CTA misses and they never regroup.

Before each work item, let the load warp wait until three quarters of the running CTAs have started the same round, for at most a quarter of its previous item's time:

```cpp
// Load warp, before work item `round`; n = number of running CTAs,
// starts = work items started so far by all CTAs.
if (round > 0) {
  if (lane == 0) atomicAdd(&starts, 1);
  uint64_t deadline = now() + (now() - item_start) / 4;
  while (*(volatile unsigned*)&starts < (round - 1) * n + 3 * n / 4 && now() < deadline)
    __nanosleep(200);
}
item_start = now();
```

CTAs ahead of the others wait; those behind never do, and the timeout ends the last round, so nothing can deadlock. Run the wait loop in the whole warp: a loop run by one lane made the compiler drop warp-uniform code across the kernel and spill registers.

## Evidence

All cases are BF16 on one sequence with 8 heads and head dimension 128, and each query block selects 25% of the KV blocks at random. TFLOPS count only the selected blocks.

**Sorted lists, forward pass on GB200:**

| Block size | Tokens | Random order | Sorted | Change |
| --- | --- | --- | --- | --- |
| 64 | 32,768 | 1,112.1 | 1,106.1 | −0.5% |
| 64 | 131,072 | 911.1 | 1,018.5 | +11.8% |
| 128 | 32,768 | 1,468.1 | 1,464.7 | −0.2% |
| 128 | 131,072 | 1,201.4 | 1,269.3 | +5.7% |

On GB300 at 524,288 tokens, shuffling every list made every launch take 426–428 ms, against about 230 ms for launches whose CTAs stayed together.

**Ordered work items and waves, backward pass on GB200,** 128-token blocks, 524,288 tokens:

| Schedule | TFLOPS |
| --- | --- |
| Natural order, cluster launch control | 839.9 |
| Bins and midpoints, cluster launch control | 884.5 (+5.3%) |
| Bins and midpoints, 152-CTA waves | 1,153.0 (+37%) |

The waves took 216 launches, all inside the timed region. Before ordering, 14.87% of L2 reads hit; in one wave from the middle of the ordered run, 94.78% did.

With 64-token blocks at 262,144 tokens, the bins alone raised the L2 hit rate from 51.94% to 80.75% and throughput from about 742 to 951 TFLOPS. With the same order, one full grid under cluster launch control lost 18%, 37%, and 41% to SM-sized waves at 262,144, 524,288, and 1,048,576 tokens.

**Pacing, forward pass on GB300,** 524,288 tokens:

| Block size | Before | After |
| --- | --- | --- |
| 64 | 1,008.2 | 1,223.5 (+21.4%) |
| 128 | 1,417.2 | 1,586.7 (+12.0%) |

Two passes each. Before pacing, each launch took either about 230 ms or 300–345 ms, and which one was a matter of chance; with pacing, every 64-block launch took 227–234 ms. The comparison also includes a fix for register spills, which moved the smaller sizes, where pacing is off, by −0.8% to +2.3%.

## When to use it

- **Only when one head's working set exceeds L2.** Below that, sorting changed throughput by less than 0.5%, and the backward order was neutral at 65,536 tokens.
- **Sort the lists** wherever they are made; the sort is free there.
- **Order backward work items by list length and midpoint,** and launch them in SM-sized waves when a dynamic scheduler would let the running set spread.
- **Pace with a quorum and a timeout,** not a barrier, when CTAs drift apart within a launch.

## Things to remember

- **Above L2, CTAs share blocks only when they are at the same point of their sweeps.**
- **Ordered waves took a backward pass from 840 to 1,153 TFLOPS,** and pacing took a forward pass from 1,008 to 1,224, both at 524,288 tokens.

[clc]: https://lpc0220.github.io/blog/cluster-launch-control/
