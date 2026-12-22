---
layout: post
title: "Order GEMM Output Tiles So the Running CTAs Share Operands in L2"
author: "Pengcheng Li"
date: "2026-12-21"
description: "Which operand neighboring GEMM tiles share, how to choose the raster axis from the operand sizes, and a blocked raster for shapes where neither operand fits in L2."
series: "Effective GPU Kernel Programming · Item 60"
---

*Effective GPU Kernel Programming · Item 60*

## What neighboring tiles share

Output tile (m, n) of C = A × B reads row slab m of A (tile rows × K) and column slab n of B (K × tile columns). A persistent GEMM ([item 148][persistent]) walks the tiles in some order, and the clusters running at once, 76 two-CTA clusters on GB200's 152 SMs, hold neighboring positions in that order. Neighbors that share a slab read it from L2; a slab that comes back only after the order has moved far away has been evicted.

## Choose the raster axis from the operand sizes

A raster order varies one tile coordinate fastest:

```cpp
// t = position in the order; tiles_m x tiles_n output tiles.
int m = t / tiles_n, n = t % tiles_n;     // along N: neighbors share an A slab
// int n = t / tiles_m, m = t % tiles_m;  // along M: neighbors share a B slab
```

Along N, the running clusters share one or two A slabs, and B column slab n returns only after the order has swept every column of B. B is then reused from L2 only if all of B fits. Along M, the roles swap: all of A has to fit. So run along N when B is the smaller operand, along M when A is, and treat an axis whose re-swept operand exceeds L2 as a loss.

## When neither operand fits: a blocked raster

When both A and B exceed L2, either axis re-reads one of them from DRAM. A blocked raster walks a block of BM × BN tiles before it moves on, so the running clusters touch only BM slabs of A and BN slabs of B:

```cpp
// Blocks of BM x BN tiles, M fastest inside a block and across blocks.
// Assumes tiles_m % BM == 0 and tiles_n % BN == 0; otherwise the last
// block row and column need their real sizes.
int block    = t / (BM * BN), pos = t % (BM * BN);
int blocks_m = tiles_m / BM;
int m = (block % blocks_m) * BM + pos % BM;
int n = (block / blocks_m) * BN + pos / BM;
```

Each cluster takes positions `cluster, cluster + clusters, cluster + 2 × clusters, …`, a static loop, so the running clusters always hold consecutive positions. Choose BM and BN by sweeping: the block's slabs have to fit in L2 with room to spare, and many sizes in between perform alike.

## Evidence

**Raster axis, dense GEMM on GB200.** BF16 with 256 × 256 two-CTA tiles, cluster launch control:

| M × N × K | A | B | Along N | Along M | Along M vs N |
| --- | --- | --- | --- | --- | --- |
| 14,080 × 5,120 × 2,048 | 58 MB | 21 MB | 2,011.9 | 1,907.5 | −5.2% |
| 14,080 × 2,048 × 4,096 | 115 MB | 17 MB | 1,905.1 | 1,426.2 | −25.1% |
| 30,720 × 5,120 × 2,048 | 126 MB | 21 MB | 2,111.0 | 1,415.1 | −33.0% |
| 30,720 × 2,048 × 4,096 | 252 MB | 17 MB | 2,011.7 | 1,356.4 | −32.6% |

B fits in every case, so along N holds up, and along M falls further behind as A grows past L2.

In a BF16 grouped GEMM on GB200 with 128 experts stacked along M, each expert with its own B, along M also crossed an expert boundary every few tiles. It lost 19.6% to 38.0% on four shapes with 112,368 or 245,760 rows in total.

**Blocked raster, NVFP4 GEMM on GB200,** M = N = K = 16,384: 256 × 128 two-CTA tiles, so each A slab is 2 MB and each B slab is 1 MB; a static persistent loop over 76 clusters, with constant scale factors:

| BM × BN | A and B slabs in a block | TFLOPS | % of peak |
| --- | --- | --- | --- |
| 1 × 1 (along N) | 3 MB | 6,482 | 64.8% |
| 4 × 8 | 16 MB | 7,533 | 75.3% |
| 8 × 8 | 24 MB | 7,629 | 76.3% |
| 16 × 8 | 40 MB | 7,724 | 77.2% |
| 16 × 16 | 48 MB | 7,679 | 76.8% |
| 32 × 32 | 96 MB | 7,407 | 74.1% |
| 64 × 64 | 192 MB | 6,509 | 65.1% |

Blocks from 16 to 64 MB of slabs measured within noise of each other. At 96 MB the gain shrank, and at 192 MB it was gone. On a shape whose A fits in L2 (M = 14,080, N = 2,048, K = 4,096, A of 29 MB), blocking was identical to the plain order within noise.

## When to use it

- **Run along the axis whose re-swept operand fits in L2;** for most shapes, along N when B is smaller and along M when A is.
- **Use a blocked raster when both operands exceed L2,** with a static order and a block size found by a sweep.
- **Keep the plain raster when one operand fits;** blocking then gains nothing.

## Things to remember

- **Neighbors in the order share one operand; the other is re-read after a full sweep,** so it must fit in L2.
- **Along M lost a third on dense GEMMs whose A exceeded L2,** and a blocked raster raised a 16,384³ NVFP4 GEMM from 64.8% to 77.2% of peak.

[persistent]: https://lpc0220.github.io/blog/persistent-kernels/
