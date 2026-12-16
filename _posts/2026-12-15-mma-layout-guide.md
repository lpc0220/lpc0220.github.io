---
layout: post
title: "Choose Among the Seven MMA Data-Path Layouts"
author: "Pengcheng Li"
date: "2026-12-15"
description: "Compare Blackwell's seven tcgen05 MMA layouts, their use cases, and recorded atom rates for shared-memory and tensor-memory inputs."
series: "Effective GPU Kernel Programming · Item 145"
---

*Effective GPU Kernel Programming · Item 145*

## Seven layouts, selected by M, CTA group, sparsity, and .ws

Blackwell's `tcgen05.mma` has seven data-path layouts, A–G. They determine how the matrix work and the TMEM result are organized. They are **layouts, not numerical formats or distinct opcodes**. The layout is chosen by M, the CTA group, sparsity, and `.ws`, not by which instruction form or data type you use. The [PTX specification][ptx] selects them as follows:

| Layout | M | CTA group | Required mode |
| --- | ---: | ---: | --- |
| A | 256 | 2 | Dense or structured-sparse A |
| B | 128 | 2 | Dense A |
| C | 128 | 2 | Structured-sparse A; half the datapath |
| D | 128 | 1 | Dense or structured-sparse; normal or `.ws` |
| E | 64 | 1 | `.ws` |
| F | 64 | 1 | Normal, without `.ws`; half the datapath |
| G | 32 | 1 | `.ws` |

CTA group 2 spans two SMs; group 1 runs within one CTA on one SM. Structured-sparse means the instruction's compressed-A form with metadata, such as 2:4 for BF16; a block-sparse attention mask does not qualify.

## Measured atom rates

Shapes are whole atoms, including both peers for CTA group 2. Rows use the normal instruction unless `.ws` or `.sp` is shown.

| Layout | Representative atom M × N × K | SMs | SMEM-A cycles/atom | TMEM-A cycles/atom |
| --- | --- | ---: | ---: | ---: |
| A | Normal 256 × 256 × 16 | 2 | 128.1 | 128.1 |
| B | Normal 128 × 256 × 16 | 2 | 64.1 | — |
| C | `.sp` 128 × 256 × 32 | 2 | 128.1 | — |
| D | Normal 128 × 256 × 16 | 1 | 128.2 | 128.1 |
| E | `.ws` 64 × 256 × 16 | 1 | 80.2 | 76.1 |
| F | Normal 64 × 256 × 16 | 1 | 128.2 | 128.1 |
| G | `.ws` 32 × 256 × 16 | 1 | 76.2 | — |

*BF16 inputs, FP32 accumulation, GB200 (`sm_100a`) at about 2.06 GHz. Steady-state rate of 2048 back-to-back atoms and one commit, minimum of 3 repetitions (≤0.2% spread); operand preparation excluded; compiler version not recorded. B stays in shared memory. "—" means not measured, not unsupported. Layout C has logical K=32 with compressed A; dense rows use K=16.*

## Where each layout fits

**A: share operand delivery across a larger cooperative tile.** The M=256 pair stages complementary operand slices, raising reuse without widening either CTA's buffers ([item 1][two-cta]). Its 128.1 cycles cover two SMs; two independent layout-D atoms on those SMs do the same work in 128.2, so cooperation must pay through reuse ([item 2][one-cta]).

**B: cooperate at M=128.** Each peer gets 64 output rows on the full dense datapath. Its 64.1 cycles also cover two SMs; it does not double layout D's per-SM rate.

**C: expect no sparse gain from small cooperative tiles.** A K=32 atom runs at half datapath and takes 128.1 cycles, matching two dense layout-B K=16 atoms (128.2). When the work allows, compare sparse layout A (M=256) or independent one-CTA sparse tiles.

**D: start here for a 128-row tile in one CTA.** It needs no cross-CTA protocol. `.ws` at M=128 stays in layout D and is slower: 138.2 versus 128.2 cycles at M128N256.

**E: pack 64-row products across both lane halves.** A 64-by-N result occupies 128 lanes and N/2 columns. It takes 80.2 cycles with SMEM-A and 76.1 with TMEM-A, versus layout F's 128.2; TMEM-A also allows a different A per half. A B-collector fill/use chain reaches 64.2. Count any copy into TMEM; see [item 7][ws].

**F: keep the normal 64-row layout only when adapting to E costs more.** It takes 128.2 cycles with half the datapath idle and has no atom-rate advantage at this shape.

**G: use M=32 for genuinely small work.** `.ws` allows M=32, which traps in the normal form. At 76.2 cycles it is only 5% faster than layout E for half the rows; fill an M=64 tile when compatible work exists.

## Things to remember

- **Choose useful M, cooperation scope, and sparsity first; then compare legal forms and operand sources.** The resulting layout dictates how producers and consumers address TMEM.
- **Compare atoms at equal work and equal SM count.** Two-CTA rates cover two SMs, and equal FLOPs do not make two shapes interchangeable. These are GB200 rates; check legality and rates on each target, including Rubin.

[ptx]: https://docs.nvidia.com/cuda/parallel-thread-execution/
[two-cta]: https://lpc0220.github.io/blog/two-cta-mma/
[one-cta]: https://lpc0220.github.io/blog/one-cta-mma/
[ws]: https://lpc0220.github.io/blog/ws-mma-layout/
