---
layout: post
title: "Choose Among 7 MMA Data-Path Layouts"
author: "Pengcheng Li"
date: "2026-12-15"
description: "Compare Blackwell's seven tcgen05 MMA layouts, their use cases, and recorded atom rates for shared-memory and tensor-memory inputs."
series: "Effective GPU Kernel Programming · Item 145"
---

*Effective GPU Kernel Programming · Item 145*

## Seven layouts, selected by M, CTA group, sparsity, and .ws

Blackwell's `tcgen05.mma` has seven data-path layouts, A–G. They determine how the matrix work and the TMEM result are organized. They are **layouts, not numerical formats or distinct opcodes**. The layout is decided only by M, the CTA group, sparsity, and `.ws`; N, K, and the data type must be legal for that layout but do not change it. The [PTX specification][ptx] defines:

| Layout | M | CTA group | Sparsity | MMA form | Legal N |
| --- | ---: | ---: | --- | --- | --- |
| A | 256 | 2 | Dense or sparse | Normal only | 16–256, step 16 |
| B | 128 | 2 | Dense | Normal only | 16–256, step 16 |
| C | 128 | 2 | Sparse | Normal only | 16–256, step 16 |
| D | 128 | 1 | Dense or sparse | Normal or `.ws` | 8–256, step 8; `.ws`: 64, 128, 256 |
| E | 64 | 1 | Dense or sparse | `.ws` only | 64, 128, 256 |
| F | 64 | 1 | Dense or sparse | Normal only | 8–256, step 8 |
| G | 32 | 1 | Dense or sparse | `.ws` only | 64, 128, 256 |

*N steps are for FP16/BF16. Sparse `.ws` allows only N = 64 or 128; `i8`, `ti16`, and some `f8f6f4` forms use coarser N steps (PTX Table 50). Layouts C and F use half the datapath lanes.*

CTA group 2 spans two SMs; group 1 runs within one CTA on one SM. Sparse means the instruction's structured-sparse A with metadata, such as 2:4 for BF16; a block-sparse attention mask does not qualify.

The data type sets K: a dense atom spans 32 bytes of each A row, and sparsity doubles the logical K.

| `.kind` | A/B elements | Dense K | Sparse K | Layouts |
| --- | --- | ---: | ---: | --- |
| `f16` | FP16, BF16 | 16 | 32 | A–G |
| `tf32` | TF32 | 8 | 16 | A–G |
| `f8f6f4` | FP8, FP6, FP4 in byte containers | 32 | 64 | A–G |
| `i8` | S8, U8 | 32 | 64 | A–G; `sm_100a` and `sm_110a` only |
| `mxf8f6f4` | Block-scaled FP8, FP6, FP4 | 32 | 64 | A, B, D (no `.ws`) |
| `mxf4`, `mxf4nvf4` | Block-scaled packed FP4 | 64 | 128 | A, B, D (no `.ws`) |
| `ti16` | 16-bit integer (`.s1z4m11`) | 16 | 32 | A–G; `sm_107f` family only |

*Some targets add larger K forms for the FP8 and FP4 kinds, such as K=96 for `mxf4` on `sm_103a` and `sm_107a`; see PTX Table 50 and its target notes.*

## Where the output tile lands in TMEM

Each layout places a CTA's part of the output tile differently across TMEM's 128 lanes and 32-bit columns. In the two-CTA layouts A–C, each CTA holds half the rows in its own TMEM: the even CTA the first half, the odd CTA the second.

| Layout | Rows per CTA | Lanes used | Columns used | Lane of (m, n) | Column of (m, n) |
| --- | ---: | --- | ---: | --- | --- |
| A | 128 | All 128 | N | `m` | `n` |
| B | 64 | All 128 | N/2 | `m + 64*(n/(N/2))` | `n % (N/2)` |
| C | 64 | 16 of every 32 | N | `32*(m/16) + m%16 + a` | `n` |
| D | 128 | All 128 | N | `m` | `n` |
| E | 64 | All 128 | N/2 | `m + 64*(n/(N/2))` | `n % (N/2)` |
| F | 64 | 16 of every 32 | N | `32*(m/16) + m%16 + a` | `n` |
| G | 32 | All 128 | N/4 | `m + 32*(n/(N/4))` | `n % (N/4)` |

*Integer division. m is the row within the CTA's part of the tile and n the output column; columns are relative to the destination address. a is the lane alignment, 0 or 16, which A, D, and the sparsity metadata must share. Source: PTX data-path layout figures.*

For example, in layout A, row 200 of the pair's tile belongs to the odd CTA, so m = 72 and it sits in lane 72 of that CTA's TMEM. With the accumulator allocated at column 128, layout-D element n = 5 is in column 133. In layout F, row m = 20 lands in lane 36 + a: lane 36 when a = 0, lane 52 when a = 16. With a = 0 the 64 rows fill lanes 0–15, 32–47, 64–79, and 96–111; a = 16 fills the other 16 lanes of each group.

Warp w can access only lanes 32·(w mod 4) through 32·(w mod 4)+31, so the layout also decides what each epilogue warp drains. In A and D, a warp reads 32 rows across all N columns; in B and E, 32 rows of one column half; in G, all 32 rows of one column quarter; in C and F, 16 rows across all N columns.

## Measured atom rates

Shapes are whole atoms, including both peers for CTA group 2. N=256 except for sparse `.ws`, which allows at most N=128.

| Layout | Form | Atom M × N × K | SMs | SMEM-A cycles/atom | TMEM-A cycles/atom |
| --- | --- | --- | ---: | ---: | ---: |
| A | Normal | 256 × 256 × 16 | 2 | 128.1 | 128.1 |
| A | `.sp` | 256 × 256 × 32 | 2 | 128.1 | — |
| B | Normal | 128 × 256 × 16 | 2 | 64.1 | — |
| C | `.sp` | 128 × 256 × 32 | 2 | 128.1 | — |
| D | Normal | 128 × 256 × 16 | 1 | 128.2 | 128.1 |
| D | `.ws` | 128 × 256 × 16 | 1 | 138.2 | — |
| D | `.sp` | 128 × 256 × 32 | 1 | 160.1 | 128.1 |
| D | `.ws.sp` | 128 × 128 × 32 | 1 | 96.1 | — |
| E | `.ws` | 64 × 256 × 16 | 1 | 80.2 | 76.1 |
| E | `.ws`, B-collector fill/use | 64 × 256 × 16 | 1 | 64.2 | — |
| E | `.ws.sp` | 64 × 128 × 32 | 1 | 80.1 | 76.1 |
| F | Normal | 64 × 256 × 16 | 1 | 128.2 | 128.1 |
| F | `.sp` | 64 × 256 × 32 | 1 | 144.1 | — |
| G | `.ws` | 32 × 256 × 16 | 1 | 76.2 | — |
| G | `.ws.sp` | 32 × 128 × 32 | 1 | 76.1 | — |

*BF16 inputs, FP32 accumulation, GB200 (`sm_100a`) at about 2.06 GHz. Steady-state rate of 2048 back-to-back atoms and one commit, minimum of 3 repetitions (≤0.2% spread); operand preparation excluded; compiler version not recorded. B stays in shared memory. "—" means not measured, not unsupported. Other data types we measured took the same cycles per atom at their own dense K, such as FP8 at K=32.*

## Where each layout fits

**A (full datapath): share operand delivery across a larger cooperative tile.** The M=256 pair stages complementary operand slices, raising reuse without widening either CTA's buffers ([item 1][two-cta]). Its 128.1 cycles cover two SMs; two independent layout-D atoms on those SMs do the same work in 128.2, so cooperation must pay through reuse ([item 2][one-cta]).

**B (full datapath): cooperate at M=128.** Each peer gets 64 output rows. Its 64.1 cycles also cover two SMs; it does not double layout D's per-SM rate.

**C (half datapath): expect no sparse gain from small cooperative tiles.** A K=32 atom takes 128.1 cycles, matching two dense layout-B K=16 atoms (128.2). When the work allows, compare sparse layout A (M=256) or independent one-CTA sparse tiles.

**D (full datapath): start here for a 128-row tile in one CTA.** It needs no cross-CTA protocol. `.ws` at M=128 stays in layout D and is slower: 138.2 versus 128.2 cycles at M128N256. `.sp` takes 160.1 cycles with SMEM-A but 128.1 with TMEM-A, the full twofold sparse rate.

**E (full datapath): pack 64-row products across both lane halves.** A 64-by-N result occupies 128 lanes and N/2 columns. It takes 80.2 cycles with SMEM-A and 76.1 with TMEM-A, versus layout F's 128.2; TMEM-A also allows a different A per half. A B-collector fill/use chain reaches 64.2. Count any copy into TMEM; see [item 7][ws].

**F (half datapath): keep the normal 64-row layout only when adapting to E costs more.** It takes 128.2 cycles and has no atom-rate advantage at this shape.

**G (full datapath): use M=32 for genuinely small work.** `.ws` allows M=32, which traps in the normal form. At 76.2 cycles it is only 5% faster than layout E for half the rows; fill an M=64 tile when compatible work exists.

## Things to remember

- **Choose useful M, cooperation scope, and sparsity first; then compare legal forms and operand sources.** The resulting layout dictates how producers and consumers address TMEM.
- **Compare atoms at equal work and equal SM count.** Two-CTA rates cover two SMs, and equal FLOPs do not make two shapes interchangeable. These are GB200 rates; check legality and rates on each target, including Rubin.

[ptx]: https://docs.nvidia.com/cuda/parallel-thread-execution/
[two-cta]: https://lpc0220.github.io/blog/two-cta-mma/
[one-cta]: https://lpc0220.github.io/blog/one-cta-mma/
[ws]: https://lpc0220.github.io/blog/ws-mma-layout/
