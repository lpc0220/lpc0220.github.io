---
layout: post
title: "Size the Tile from What L2 Can Deliver to Each SM"
author: "Pengcheng Li"
date: "2026-12-22"
description: "Divide the bytes a tile needs per K step by the MMA time to get the bytes per clock it asks of L2, compare that with what L2 delivers to each SM when all SMs load, and widen the tile along the shared operand until it fits."
series: "Effective GPU Kernel Programming · Item 70"
---

*Effective GPU Kernel Programming · Item 70*

## The bytes a tile asks for

Each K step, a GEMM tile brings its slices of A and B, and their scales, from L2 into SMEM, and the MMA consumes them. Dividing the bytes by the MMA time gives what the tile asks of L2:

> bytes per clock per SM = (A + B + scale bytes per K step) / (MMA clocks per K step)

On a Rubin GPU, a two-CTA NVFP4 MMA of 256 × 256 × 128 takes 134.7 clocks. Each CTA holds half of A and half of B: 128 rows × 64 bytes of each, plus 8 scale bytes per row. That is 18 KiB per SM per K step, or 137 bytes per clock.

## What L2 delivers

Measure it with every SM loading: one SM alone gets far more than its share. On Rubin, one SM alone received up to 304 GB/s from L2; with all 212 SMs loading, each received 157 to 180 GB/s across runs, or 65 to 75 bytes per clock at 2,412 MHz.

So the MMA can be busy at most 65 / 137 to 75 / 137, 47% to 55% of the time with this tile, whatever the rest of the kernel does.

## Widen the tile along the shared operand

Bytes per FLOP fall when more output shares each byte loaded. Two 256 × 256 tiles that share one B tile load A twice and B once for twice the output:

| Tile per two-CTA cluster | Bytes per SM per K step | MMA clocks | Bytes per clock per SM | Upper bound on MMA busy time |
| --- | --- | --- | --- | --- |
| 256 × 256 | 18 KiB | 134.7 | 137 | 47% to 55% |
| Two 256 × 256 sharing B | 27 KiB | 269.4 | 103 | 63% to 73% |

The wider tile needs room for its accumulators. Two 256-column FP32 accumulators take all 512 columns of TMEM, so the tile fits only where the scales find room elsewhere; on Rubin, an exclusive TMEM allocation gives 576 columns.

Keeping the reused operand in SMEM saves bytes too. When all of a tile row's A fits in SMEM across N, a single-tile kernel that never reloads A can beat the paired tile.

## Evidence

**NVFP4 GEMM on Rubin,** constant inputs at 2,412 MHz, two interleaved repeats, TFLOPS:

| M × N × K | 256 × 256 tile | Two tiles sharing B | Change |
| --- | --- | --- | --- |
| 27,136 × 7,168 × 16,384 | 16,687.5 | 23,086.1 | +38.3% |
| 30,720 × 4,096 × 8,192 | 17,694.9 | 20,575.4 | +16.3% |

On the first shape the two kernels ran at about 52% and 70% of the MMA peak at that clock, inside the bounds above. With random inputs, at the power limit, the first shape went from 12,973.0 to 14,812.8 (+14.2%). Pairing cut the bytes moved from L2 by 25.7% at K of 65,536 and 131,072.

A diagnostic that loaded 23% fewer bytes, with wrong results, ran 5.5% to 10.6% faster on four shapes with the 256 × 256 tile (random inputs).

**Keeping A in SMEM,** K 2,048: the single-tile kernel that keeps all of A across N reached 10,342.4 TFLOPS, against 9,237.7 for the paired tile and 8,417.9 for the single-tile kernel with A reuse turned off (random inputs).

**GB200:** the three best NVFP4 GEMM configurations, with different tiles, DRAM rates and L2 hit rates, all read L2 at 9.7 to 9.8 TB/s.

## When to use it

- **Before tuning a GEMM's pipeline,** compute the bytes per clock per SM its tile asks for, and measure what L2 delivers with every SM loading.
- **When the tile asks for more,** widen it along the operand that neighboring tiles share, as far as TMEM allows, or keep the reused operand in SMEM.
- **Recompute for each GPU and data type:** a faster MMA asks for more bytes per clock from the same tile.

## Things to remember

- **The tile's bytes per K step, divided by the MMA time, must fit what L2 delivers per SM with all SMs loading;** otherwise that ratio bounds the MMA's busy time.
- **On Rubin, sharing B between two tiles raised the bound from about half to about two thirds of the MMA peak, and NVFP4 GEMM throughput by 16% to 38%.**
