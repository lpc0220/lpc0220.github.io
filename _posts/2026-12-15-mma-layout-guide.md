---
layout: post
title: "Choose Among the Seven MMA Data-Path Layouts"
author: "Pengcheng Li"
date: "2026-12-15"
description: "Compare Blackwell's seven tcgen05 MMA layouts, their use cases, and recorded atom rates for shared-memory and tensor-memory inputs."
series: "Effective GPU Kernel Programming · Item 145"
---

*Effective GPU Kernel Programming · Item 145*

## Insight: choose the layout around the work

Blackwell's `tcgen05.mma` has seven data-path layouts, A–G. They determine how matrix work and TMEM storage are organized. Choosing an atom therefore involves more than selecting M, N, and K: the CTA group, structured sparsity, and weight-stationary (`.ws`) mode also matter.

These are **seven layouts, not seven numerical formats or seven unique opcodes**. Multiple instruction forms can share a layout. The [PTX specification][ptx] selects the layout through the following combinations:

| Layout | M | CTA group | Required mode |
| --- | ---: | ---: | --- |
| A | 256 | 2 | Dense or structured-sparse A |
| B | 128 | 2 | Dense A |
| C | 128 | 2 | Structured-sparse A; half the datapath |
| D | 128 | 1 | Dense or structured-sparse; normal or `.ws` |
| E | 64 | 1 | `.ws` |
| F | 64 | 1 | Normal, without `.ws`; half the datapath |
| G | 32 | 1 | `.ws` |

CTA group 2 cooperates across two SMs. Group 1 operates within one CTA on one SM. Here, structured sparsity means the instruction's compressed-A representation and metadata, such as 2:4 sparsity for BF16. A block-sparse attention mask alone does not satisfy that requirement.

## Recorded microbenchmark results

The table uses BF16 inputs, FP32 accumulation, and N=256 throughout. Each shape describes the **whole atom**, including both peers for CTA group 2. All entries use the normal instruction unless `.ws` or `.sp` is shown.

| Layout | Representative atom M × N × K | SMs | SMEM-A cycles/atom | TMEM-A cycles/atom |
| --- | --- | ---: | ---: | ---: |
| A | Normal 256 × 256 × 16 | 2 | 128.1 | 128.1 |
| B | Normal 128 × 256 × 16 | 2 | 64.1 | — |
| C | `.sp` 128 × 256 × 32 | 2 | 128.1 | — |
| D | Normal 128 × 256 × 16 | 1 | 128.2 | 128.1 |
| E | `.ws` 64 × 256 × 16 | 1 | 80.2 | 76.1 |
| F | Normal 64 × 256 × 16 | 1 | 128.2 | 128.1 |
| G | `.ws` 32 × 256 × 16 | 1 | 76.2 | — |

SMEM-A and TMEM-A refer to the source of A; B remains in shared memory. A dash means that the saved table has no measurement for that exact combination, not that the form is unsupported. Layout C uses logical K=32 with compressed A storing half its entries; the dense rows use K=16.

These GB200 `sm_100a` results were recorded August 27, near 2.06 GHz. Each test issued 2048 atoms followed by one commit, reporting the minimum of three repetitions with at most 0.2% spread. Separate numeric checks verified the benchmark families' operand mappings; timing loops used uninitialized operands. These are **steady-state rates**, excluding operand preparation. The exact compiler version was not preserved.

## Where each layout fits

**A: share operand delivery across a larger cooperative tile.** The M=256 pair stages complementary operand slices, increasing reuse without widening each CTA's private buffer. Use it for compatible work tiles that amortize cooperation. [Item 1][two-cta] explains the storage accounting; [item 2][one-cta] discusses when independence is preferable.

**B: cooperate without padding M to 256.** The joint M=128 tile gives each peer 64 output rows while retaining the full dense datapath. Use it when work fits this smaller joint shape and operand sharing justifies two CTAs. Its 64.1-cycle rate consumes two SMs, rather than doubling throughput per SM over layout D.

**C: account for the half-datapath cost of small cooperative sparse tiles.** Its logical K=32 atom takes 128.1 cycles, essentially matching two dense layout-B K=16 atoms at 128.2 cycles combined. This shape therefore does not obtain a twofold dense-equivalent throughput gain from sparsity. When useful work permits, compare M=256 sparse layout A; also consider independent one-CTA sparse tiles.

**D: start here for a useful 128-row tile within one CTA.** It provides the standard M=128 organization without a cross-CTA MMA protocol. Adding `.ws` leaves M=128 in layout D; it does not select layout E. Our M128N256 measurement rises from 128.2 to 138.2 cycles with `.ws`.

**E: pack naturally 64-row products across both lane halves.** A 64-by-N FP32 output occupies 128 lanes and N/2 columns. At N=256, SMEM-A takes 80.2 cycles versus layout F's 128.2; TMEM-A takes 76.1 and allows different A matrices in the lane halves. Use it for small attention tiles and packed intermediate chains, as [item 7][ws] explains. A separate B-collector fill/use chain reached 64.2 cycles when B was reused.

**F: retain the normal 64-row organization when conversion would cost more than packing saves.** M64N256 takes 128.2 cycles with half the datapath unused. Consider it when operands or consumers require this organization and adapting them to layout E would outweigh the MMA saving. It offers no atom-rate advantage for this measured shape.

**G: use the supported 32-row form for genuinely small work.** `.ws` permits M=32, where the tested normal form traps. Its 76.2 cycles at N=256 saves only about 5% over layout E's M=64. Use it to avoid unwanted rows; compare filling an M=64 tile when compatible work items make that possible.

## Compare work volume and hardware together

A 128.1-cycle layout-A atom computes twice the output area of a 128.2-cycle layout-D atom, but uses two SMs. Two independent D tiles on those same two SMs have essentially the same implied arithmetic rate. Layout B's shorter atom time likewise reflects its two-SM scope. Cooperation must pay through reuse or the surrounding pipeline.

Layout E and layout D also have different useful work per atom. At equal volume, M64N256 `.ws` takes 80.2 cycles with SMEM-A, whereas normal M128N128 takes 64.2. The former is useful because the computation needs its 64-row shape and packed organization; equal FLOPs do not make two matrix shapes interchangeable.

Changing A from SMEM to TMEM barely affects the measured normal dense rates; layout E improves from 80.2 to 76.1 cycles. Include any transfers and layout conversions when deciding whether TMEM-A benefits the complete kernel.

**Choose useful M, cooperation scope, and sparsity first; then compare legal forms and operand sources.** The resulting layout determines how producers and consumers must handle TMEM. Numerical-format support, legal shapes, and compiler requirements still need checking for the target architecture; this table is measured on GB200 and is not a Rubin performance table.

[ptx]: https://docs.nvidia.com/cuda/parallel-thread-execution/
[two-cta]: https://lpc0220.github.io/blog/two-cta-mma/
[one-cta]: https://lpc0220.github.io/blog/one-cta-mma/
[ws]: https://lpc0220.github.io/blog/ws-mma-layout/

<!-- Authoring sources, relative to this file:
../../../source/ptx_isa_9.4.txt, section 9.7.18.10.5, data-path layout table
../../../knowledge/instructions/mma/tcgen05_mma.md, sections 3.6 and 4.3
../../microbench/mma/RESULTS.md, dense and sparse BF16 rows
../../microbench/mma/README.md, layouts, legality, and methodology
../../microbench/mma/dense_2sm_f16.cu, whole-pair shape and verification
../../microbench/mma/sparse_2sm_f16.cu, layout C and logical sparse K
../../microbench/mma/dense_ws_1sm_f16.cu, layouts E/G and collector reuse
../../microbench/mma/mb_common.cuh, steady-state methodology
The comparison uses saved measurements, not new GPU runs.
-->
