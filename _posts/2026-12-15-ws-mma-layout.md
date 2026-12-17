---
layout: post
title: "Dual-Pack 64-Row Products with the .ws MMA Layout"
author: "Pengcheng Li"
date: "2026-12-15"
description: "Use Blackwell's .ws layout for 64-row products, pack results across both TMEM lane halves, and compare SMEM and TMEM operand rates."
series: "Effective GPU Kernel Programming · Item 6"
---

*Effective GPU Kernel Programming · Item 6*

## A 64-row product leaves half the lanes unused

In attention, a 64-token block gives a matrix product 64 output rows. With Blackwell's normal `tcgen05.mma`, M=64 selects data-path layout F: the FP32 result occupies 64 of TMEM's 128 lanes. Padding to M=128 needs useful work for the extra rows.

## Fold the output columns into the lane dimension

For M=64, `tcgen05.mma.ws` (weight-stationary) selects layout E. A 64-by-N FP32 result occupies all 128 lanes and N/2 columns. For output element `(m, n)`, relative to the destination's base column:

```text
lane   = m + 64 * (n / (N/2))     // integer division
column = n % (N/2)
```

At N=256, lanes 0–63 hold output columns 0–127 and lanes 64–127 hold columns 128–255, in the same 128 TMEM columns.

![Normal M64 output uses 64 lanes and 256 columns; the .ws layout folds its two column halves into 128 lanes and 128 columns.](/assets/images/ws-mma-layout/ws-mma-layout.svg)

The result is still 16384 FP32 values, now in **128 columns across all lanes instead of 256 columns across half the lanes**. TMEM is allocated by columns, so the saved columns can hold other intermediates.

The source of A decides what the two halves compute. With A in shared memory, both halves share A, giving one ordinary 64-by-256 product with a packed output:

```text
D0 = A × B0     // lanes 0–63
D1 = A × B1     // lanes 64–127
```

With A in TMEM, each half reads A from its own 64 lanes, so one M64N256 issue performs two independent M64N128 products:

```text
D0 = A0 × B0    // A0 in lanes 0–63
D1 = A1 × B1    // A1 in lanes 64–127
```

B0 and B1 are the two 128-column slices of B in shared memory. The TMEM-A form fits chains in which an earlier product already left a dual-packed intermediate in TMEM. A numeric probe with distinct A0 and A1 confirms this mapping.

One elected thread issues the PTX instruction:

```text
// idesc: BF16 inputs, FP32 accumulation, M = 64, N = 256; p: accumulate into D
tcgen05.mma.ws.cta_group::1.kind::f16 [d_tmem], [a_tmem], b_desc, idesc, p;
```

Consumers must read layout E: the thread for lane `l` owns logical row `l % 64` in column half `l / 64`. A normal-layout reader assigns values to the wrong coordinates.

## Measured atom rates

Every row performs 524288 FLOPs per atom.

| Atom | Shape M × N × K | A in SMEM: cycles/atom | A in TMEM: cycles/atom |
| --- | --- | ---: | ---: |
| Normal MMA | 64 × 256 × 16 | 128.2 | 128.1 |
| Normal MMA | 128 × 128 × 16 | 64.2 | 64.1 |
| `.ws` MMA | 64 × 256 × 16 | 80.2 | 76.1 |
| `.ws` MMA, B-collector fill/use | 64 × 256 × 16 | 64.2 | — |

*BF16 inputs, FP32 accumulation, one CTA, GB200 (`sm_100a`) at about 2.06 GHz. Steady-state rate of 2048 back-to-back atoms and one commit, minimum of 3 repetitions (≤0.2% spread); operand preparation excluded; compiler version not recorded. Separate numeric checks verified the operand and output mappings. "—" means not measured.*

For the same M64N256 shape, `.ws` delivers 1.60× the normal atom's throughput with SMEM-A and 1.68× with TMEM-A. A normal M128N128 atom performs the same FLOPs in 64.2 cycles, but equal FLOPs do not make it the same computation; `.ws` pays off when the work is naturally 64 rows.

TMEM-A reduces the `.ws` atom from 80.2 to 76.1 cycles (5.1%), while normal MMA is unchanged. That favors keeping an existing intermediate in TMEM, not copying A there for this alone. The collector row requires an explicit fill/use chain on a reused B; layout packing and collector reuse are separate choices.

## When to use it

Use layout E for 64-row work with useful columns in both halves, especially when TMEM columns are scarce or packed intermediates feed further MMAs. Independent products must match the supported half shapes, and every consumer, whether conversion, softmax, or the next MMA, must preserve the packed interpretation. `.ws` exists only with `cta_group::1`; see [item 2][one-cta] and the [PTX specification][ptx].

## Things to remember

- **For M=64, `.ws` packs both output-column halves across all 128 lanes**, using half the TMEM columns of the normal layout.
- **TMEM-A allows independent A halves and a 5% faster atom.** Account for operand preparation and consumer layout before claiming a kernel speedup.

[ptx]: https://docs.nvidia.com/cuda/parallel-thread-execution/
[one-cta]: https://lpc0220.github.io/blog/one-cta-mma/
