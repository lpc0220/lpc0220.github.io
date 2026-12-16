---
layout: post
title: "Use a Two-CTA MMA Tile to Share Operand Delivery Across SMs"
author: "Pengcheng Li"
date: "2026-12-15"
description: "Use a cooperative Blackwell MMA tile to increase operand reuse without giving each CTA a wider private operand buffer."
series: "Effective GPU Kernel Programming · Item 1"
---

*Effective GPU Kernel Programming · Item 1*

## Independent CTAs repeat operand delivery

A GEMM kernel can have well-pipelined loads and efficient tensor-core instructions yet stage the same operand tile in several CTAs' shared memories. L2 reuse can reduce HBM traffic; it does not remove those separate shared-memory fills.

Consider BF16 GEMM with FP32 accumulation, computing a 256-by-256 output region with four independent 128-by-128 CTA tiles:

```text
C00 += A0 × B0       C01 += A0 × B1
C10 += A1 × B0       C11 += A1 × B1
```

With a reduction stage of 64, each A slice (128×64) and B slice (64×128) occupies 16 KiB. The four CTAs stage A0, A1, B0, and B1 twice each: **128 KiB per reduction stage**. A wider N tile per CTA reduces duplication but enlarges each CTA's B staging, which can cost pipeline depth.

## Make the MMA tile larger than one CTA's operand tile

Blackwell's `tcgen05.mma.cta_group::2` executes one MMA across two CTAs, using operands and tensor memory from both. With a joint 256-by-256 tile, each peer stages 128 rows of A and 128 columns of B, and the joint MMA forms all four products. Peer 0 stages A0 and B0, and peer 1 stages A1 and B1. Each slice is loaded once: **64 KiB per reduction stage** for the pair, and 32 KiB per peer, the same as an independent 128-by-128 tile but for twice its output.

These counts are logical operand payload staged into shared memory for the same output region, excluding output traffic and transaction overhead. They do not imply that HBM traffic or runtime halves.

![Logical operand delivery for four independent CTA tiles versus a cooperative two-CTA tile.](/assets/images/two-cta-mma/two-cta-mma.svg)

*The same output region requires four independent 128-by-128 tiles or one cooperative 256-by-256 tile. The diagram shows logical slices, not physical SMEM swizzles or TMEM addresses.*

Two-CTA MMA is distinct from TMA multicast: the former computes with peer-owned slices; the latter broadcasts one copy's payload to several CTAs. `cta_group::2` on a TMA copy changes completion-barrier routing; it does not request a broadcast. The [PTX specification][ptx] defines the supported shapes and operand layouts.

Both CTAs load their slices and drain their output rows; one thread issues the joint MMA. The pipeline must wait for both peers' loads before issue, for MMA completion before reusing operand buffers, and for accumulator completion before the epilogues read TMEM. Allocation and teardown must cover both peers.

## Wide N gains; narrow N does not

The comparison below uses BF16 GEMM on GB200 with the same GPU, input fill, and raster along N. Both kernels use K stages of 64 and five operand stages. The one-CTA kernel uses N=128 per CTA; the two-CTA kernel uses N=256 per pair for wide N and a 128-column pair tile for N=128.

| GEMM shape (M, N, K) | One CTA (TFLOP/s) | Two CTAs (TFLOP/s) | Two-CTA speedup |
| --- | ---: | ---: | ---: |
| (14080, 5120, 2048) | 1582 | 1944 | 1.23× |
| (30720, 5120, 2048) | 1591 | 1986 | 1.25× |
| (30720, 2048, 4096) | 1543 | 1934 | 1.25× |
| (30720, 128, 2048) | 702 | 689 | 0.98× |

*Whole-kernel results; the designs differ in tile geometry and coordination, so they do not isolate operand sharing. Compiler version not recorded.*

Wide N gained 23–25%; the narrow case slightly favored one CTA. Halving the staged payload did not halve runtime: MMA execution, the epilogue, cache behavior, and cluster coordination remain. To attribute a gain to a mechanism, profile the load, MMA, and epilogue roles as in the [profiling article][profiling].

## When to use it

Use a two-CTA tile when adjacent output tiles reuse operands, the joint M/N shape is well utilized, and a wider independent tile would cost shared memory or pipeline depth. Choose tile width and stage count together.

Keep a one-CTA path for work that does not amortize cooperation. Narrow N alone is not that case: a joint 256-by-128 tile still shares B, at about the same arithmetic rate as two independent 128-by-128 tiles on the same two SMs. Short MMA chains, incompatible sparse selections, and heavy epilogues can tip the balance, and a peer that is late loading or draining stalls the pair; [item 2][one-cta] covers these cases. For sparse or irregular kernels, first confirm that paired work items share operands. Compare complete configurations under [matched measurement][measurement]; [CUTLASS][cutlass] likewise offers one-SM and two-SM schedules as alternatives.

## Things to remember

- **Use a cooperative MMA tile to get more reuse per private operand buffer.** Here, each peer stages a 128×64 A slice and a 64×128 B slice for a joint 256×256 tile.
- **Compare equal output work and complete pipelines.** Shared staging can preserve pipeline depth; coordination, accumulator storage, tails, and cache locality decide the runtime.

[ptx]: https://docs.nvidia.com/cuda/parallel-thread-execution/
[cutlass]: https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html
[profiling]: https://lpc0220.github.io/blog/profiling-gpu-kernels/
[measurement]: https://lpc0220.github.io/blog/fair-gpu-kernel-measurement/
[one-cta]: https://lpc0220.github.io/blog/one-cta-mma/
