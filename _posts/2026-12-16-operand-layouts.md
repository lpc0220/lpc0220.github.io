---
layout: post
title: "Route MMA Operands Through GMEM, SMEM, and TMEM"
author: "Pengcheng Li"
date: "2026-12-16"
description: "What GMEM, SMEM, and TMEM each hold for a Blackwell tcgen05.mma, which instructions move data between them, and where to place the operands of a chained product."
series: "Effective GPU Kernel Programming · Item 145"
---

*Effective GPU Kernel Programming · Item 145*

## Three memories around one MMA

A `tcgen05.mma` reads its operands from SMEM and TMEM and writes its result to TMEM. The data starts and ends in GMEM. Each memory has a fixed role:

| Memory | Holds for the MMA | Layout |
| --- | --- | --- |
| GMEM | A, B, and the final D | A strided tensor with one contiguous dimension |
| SMEM | B always; A optionally | Swizzled tiles, read through a 64-bit SMEM descriptor |
| TMEM | D always; A optionally | 128 lanes of 32-bit columns, matrix rows on lanes |

B never lives in TMEM, and the MMA never writes D to SMEM. [Item 146][swizzle] covers the SMEM swizzle, and [item 147][descriptors] covers the descriptors that tie the GMEM and SMEM layouts together.

## Paths between them

No instruction copies between GMEM and TMEM, or from TMEM to SMEM. Those transfers pass through SMEM or registers:

| From → to | Instruction | Issued by | Done by |
| --- | --- | --- | --- |
| GMEM → SMEM | `cp.async.bulk.tensor` (TMA) | One thread, with a tensor map | TMA unit |
| GMEM → SMEM | `cp.async.bulk` | One thread, contiguous bytes, no tensor map | TMA unit |
| GMEM → SMEM | `cp.async` | Each thread, 4, 8, or 16 bytes | Load/store unit |
| SMEM → GMEM | `cp.async.bulk.tensor`, `cp.async.bulk` | One thread | TMA unit |
| SMEM → GMEM, adding into it | `cp.reduce.async.bulk.tensor`, `cp.reduce.async.bulk` | One thread | TMA unit |
| SMEM → another CTA's SMEM | `cp.async.bulk` | One thread | TMA unit |
| SMEM → TMEM | `tcgen05.cp` | One thread, with an SMEM descriptor | Tensor core |
| TMEM → TMEM | `tcgen05.shift` | One thread; moves each row down one lane | Tensor core |
| Registers → TMEM | `tcgen05.st` | Each warp, into its own 32-lane quarter | Tensor core |
| TMEM → registers | `tcgen05.ld` | Each warp, from its own 32-lane quarter | Tensor core |
| Registers ↔ SMEM | `st.shared`, `stmatrix`, `ld.shared`, `ldmatrix` | Each thread or warp | Load/store unit |
| Registers → another CTA's SMEM | `st.async` | Each thread | Load/store unit |
| Registers ↔ GMEM | `ld.global`, `st.global` | Each thread | Load/store unit |
| A, B → D | `tcgen05.mma` | One thread; A from SMEM or TMEM, B from SMEM, D in TMEM | Tensor core |

## A single GEMM: operands in SMEM, result in TMEM

```text
GMEM --TMA--> SMEM (A, B) --MMA--> TMEM (D)
TMEM --tcgen05.ld--> registers --convert--> SMEM --TMA store--> GMEM
```

A and B travel from GMEM to SMEM and stay there. Copying A on into TMEM would only add a step, and B cannot go there. D accumulates in TMEM across the K loop, and the epilogue drains it through registers and SMEM.

## A chained product: keep the next A in TMEM when its rows line up

When one product's result feeds the next, the intermediate is already in TMEM. A typical chain reads it into registers, transforms it, and writes it back for the next MMA:

```text
S = Q·K^T in TMEM --tcgen05.ld--> softmax in registers --> P
P is the next A, rows = next M:  --tcgen05.st--> TMEM --> O += P·V
otherwise:                        --st.shared--> SMEM --> next MMA
```

TMEM can hold only A, and only row-major: lane m holds row m of the next product's M. That fixes the choice:

- **The intermediate is the next A, with its rows as the next M:** write it to TMEM with `tcgen05.st`. Each warp writes back the rows it read, and SMEM sees no traffic.
- **The intermediate is the next B, or its rows are not the next M:** write it to SMEM, where the descriptor can read it K-major or MN-major.

Attention's backward pass shows both cases. With S^T = K·Q^T in TMEM, KV positions sit on the lanes. P^T and dS^T are the A operands of dV = P^T·dO and dK = dS^T·Q, whose M is also KV, so both stay in TMEM. dQ = dS·K needs query positions as M, so dS goes to SMEM, where the MMA reads it M-major.

## The TMEM layout of A

A in TMEM has no descriptor and no swizzle:

- **Rows on lanes,** following the MMA's data-path layout: row m on lane m for layout D; for `.ws` layout E, lane i + 64h holds row i of half h ([item 6][ws]).
- **K packed into 32-bit columns:** two BF16, four FP8, or one TF32 value per column. Every dense MMA atom reads 8 columns, and the next one starts 8 columns later.

D keeps one value per 32-bit column, even for 16-bit outputs. Converting an FP32 tile of D into a BF16 A operand therefore halves its columns, so the BF16 pairs can overwrite the first half of the FP32 columns just read, with no extra TMEM.

## Evidence

Measured GB200 cycles per one-CTA MMA atom ([item 144][guide]):

| Atom | A in SMEM | A in TMEM |
|---|---|---|
| Dense, M128 × N256 × K16 | 128.2 | 128.1 |
| Sparse (`.sp`), M128 × N256 × K32 | 160.1 | 128.1 |

- A in TMEM does not slow the dense atom.
- The sparse atom covers twice the K of the dense atom and should take the same 128 cycles. With A in TMEM it does; with A in SMEM it takes 160.1 cycles, 25% longer.
- The `.ws` lane mapping was checked with one M64 × N256 × K64 product with A in TMEM. Lanes 0–63 held one 64-row A and lanes 64–127 a different one. The MMA multiplied the first A by N columns 0–127 and the second by N columns 128–255; both matched a CPU reference within 1.3e-6.

## Things to remember

- **GMEM reaches TMEM only through SMEM or registers.** Load A and B into SMEM with TMA; TMEM receives data from `tcgen05.cp`, `tcgen05.st`, or an MMA.
- **Keep an intermediate in TMEM only when it is the next A** and its rows are the next product's M; otherwise route it through SMEM.

[ws]: https://lpc0220.github.io/blog/ws-mma-layout/
[guide]: https://lpc0220.github.io/blog/mma-layout-guide/
[swizzle]: https://lpc0220.github.io/blog/swizzle/
[descriptors]: https://lpc0220.github.io/blog/mma-descriptors/
