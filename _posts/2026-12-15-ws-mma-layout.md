---
layout: post
title: "Dual-Pack 64-Row Products with the .ws MMA Layout"
author: "Pengcheng Li"
date: "2026-12-15"
description: "Use Blackwell's .ws layout for 64-row products, pack results across both TMEM lane halves, and compare SMEM and TMEM operand rates."
series: "Effective GPU Kernel Programming · Item 7"
---

*Effective GPU Kernel Programming · Item 7*

## Problem: a 64-row product leaves half the lanes unused

A small M dimension is natural in attention: a 64-token block can give a matrix product exactly 64 output rows. With Blackwell's normal `tcgen05.mma`, M=64 selects datapath layout F. The FP32 result occupies 64 of TMEM's 128 lanes, leaving half the datapath unused for that atom.

Using an M=128 atom requires useful work for the additional rows. When the computation naturally has 64 rows, the `.ws` (weight-stationary) form provides another option: pack the output's two column halves across all 128 lanes. With A in TMEM, it also supports a separate A matrix in each lane half, allowing two independent 64-row products in one issue.

## Insight: fold the output columns into the lane dimension

For M=64, `tcgen05.mma.ws` selects layout E. A logical 64-by-N FP32 output uses all 128 lanes and N/2 TMEM columns. For output element `(m, n)`, relative to the destination's base column:

```text
lane   = m + 64 * (n / (N/2))     // integer division
column = n % (N/2)
```

For M=64, N=256, lanes 0–63 contain output columns 0–127, and lanes 64–127 contain output columns 128–255. Both halves use the same 128 TMEM column positions.

![Normal M64 output uses 64 lanes and 256 columns; the .ws layout folds its two column halves into 128 lanes and 128 columns.](/assets/images/ws-mma-layout/ws-mma-layout.svg)

The output still contains 16384 FP32 values. The change is its physical organization: **128 columns across all lanes instead of 256 columns across half the lanes**. Since TMEM is allocated in columns spanning the lanes, this can leave more columns available for other intermediates.

## Techniques: match the input and consumer to the packed result

### Use it for naturally small M

Consider a 64-by-256 product. With A in shared memory, the two halves share A:

```text
D0 = A × B0     // 64×128 output, lanes 0–63
D1 = A × B1     // 64×128 output, lanes 64–127
```

B0 and B1 are the first and second 128-column slices of B. This is one ordinary 64-by-256 matrix product with a packed output layout. In our 64-token sparse-attention path, it lets the subsequent computation use both lane halves while preserving the block's 64-row organization.

### Supply independent A halves from TMEM

With A in TMEM, each datapath half reads A from its own 64 lanes. Place A0 in lanes 0–63 and A1 in lanes 64–127 at the corresponding A columns:

```text
D0 = A0 × B0    // lanes 0–63
D1 = A1 × B1    // lanes 64–127
```

One M64N256 issue now performs two independent M64N128 products. This is useful when an earlier product already produced a dual-packed intermediate for the next matrix multiplication. B remains in shared memory, with its two column slices matching the intended products. Our numeric probe verifies this mapping using different values for A0 and A1.

After the operands are ready, one elected thread issues the operation through our existing wrapper:

```cpp
tcgen05_mma_ws_f16_ts_1sm(
    d_tmem, a_tmem, b_desc,
    make_idesc_bf16_f32(64, 256, false, false),
    accumulate);
```

The surrounding pipeline must establish operand visibility and await completion before consuming D. Consumers must also follow layout E: a worker handling lane `l` owns logical row `l % 64` in column half `l / 64`. Reusing a normal-layout reader would associate values with the wrong coordinates.

## Evidence: compare equal work, then compare operand sources

These recorded GB200 `sm_100a` measurements use BF16 inputs, FP32 accumulation, K=16, and one CTA on one SM. **Every row performs 524288 FLOPs per atom**, including the normal M128N128 comparison.

| Atom | Shape M × N × K | A in SMEM: cycles/atom | A in TMEM: cycles/atom |
| --- | --- | ---: | ---: |
| Normal MMA | 64 × 256 × 16 | 128.2 | 128.1 |
| Normal MMA | 128 × 128 × 16 | 64.2 | 64.1 |
| `.ws` MMA | 64 × 256 × 16 | 80.2 | 76.1 |
| `.ws` MMA, B-collector fill/use | 64 × 256 × 16 | 64.2 | — |

For the **same 64-by-256 shape**, `.ws` delivers 1.60 times the normal atom's throughput with SMEM-A, and 1.68 times with TMEM-A. However, a normal 128-by-128 atom processes the same arithmetic volume faster than `.ws` without collector reuse. Equal FLOPs do not make these shapes interchangeable: reshaping the output can change the required operand relationships. Full lane occupancy alone does not guarantee the best atom rate.

Changing `.ws` A from SMEM to TMEM reduces the recorded atom time from 80.2 to 76.1 cycles, about 5.1%. Normal MMA shows essentially unchanged rates between the two sources. This supports keeping a suitable intermediate in TMEM when it is already there; it does not establish that copying A into TMEM solely for this purpose pays off. The timings exclude operand preparation.

The collector row measures another optimization: an initial fill followed by repeated uses of the same B. Its 64.2-cycle rate requires that reuse pattern. The default `.ws` instruction does not automatically obtain it; layout packing and collector reuse are separate choices.

The records are dated August 27, with an SM clock near 2.06 GHz. Each throughput test issued 2048 atoms and one completion commit, reporting the minimum of three repetitions with at most 0.2% spread. Separate numeric checks verified operand and output mappings; the timing loops themselves used uninitialized operand data. These are steady-state atom rates, not single-operation latency or end-to-end kernel speedups. The exact compiler version was not preserved.

## Applicability and trade-offs

Use this layout for 64-row work with useful columns in both halves, particularly when TMEM column capacity or a chain of packed intermediates matters. Two independent products must match the supported half shapes and operand layouts. Their consumers must preserve that interpretation through any conversion, softmax, or subsequent MMA.

The `.ws` form uses `cta_group::1`. Follow the [PTX specification][ptx] for supported types, shapes, synchronization, and collector lifetimes. [Item 2][one-cta] discusses where this one-CTA choice fits alongside cooperative MMA.

## Things to remember

- For M=64, `.ws` packs both output-column halves across all TMEM lanes, using half as many TMEM columns as the normal M64 layout.
- TMEM-A enables independent A halves and has a modest measured atom-rate advantage. Account for input preparation and downstream layout handling before claiming a kernel speedup.

[ptx]: https://docs.nvidia.com/cuda/parallel-thread-execution/
[one-cta]: https://lpc0220.github.io/blog/one-cta-mma/

<!-- Authoring sources, relative to this file:
../../../../docs/ATTENTION_LEARNINGS.md, Q18 and Q51
../../../knowledge/instructions/mma/tcgen05_mma.md, section 3.6
../../../source/ptx_isa_9.4.txt, tcgen05 data-path layouts and .ws semantics
../../primitives/79_tcgen05_mma_ws_f16.cuh
../../microbench/mma/RESULTS.md, dense f16 one-CTA rows
../../microbench/mma/dense_ws_1sm_f16.cu, throughput and independent-A verification
../../microbench/mma/dense_1sm_f16.cu
../../microbench/mma/mb_common.cuh, measurement scope
No new GPU runs were performed for this article.
-->
