---
layout: post
title: "Use One-CTA MMA When Cooperation Does Not Repay Its Cost"
author: "Pengcheng Li"
date: "2026-12-15"
description: "Keep short MMA chains and incompatible sparse work independent, and choose the CTA group around useful operand reuse."
series: "Effective GPU Kernel Programming · Item 2"
---

*Effective GPU Kernel Programming · Item 2*

## Problem: sharing operands adds a dependency on a peer

The [previous item][two-cta] used Blackwell's two-CTA MMA to share operand delivery across SMs. Both CTAs contribute operand slices to a joint matrix product. That sharing also couples their progress: the operation needs both peers' operands, and buffer reuse must respect joint completion.

One-CTA MMA is useful when keeping work independent saves more than cooperation gains. Three concrete cases are short MMA chains, sparse tiles with different operand selections, and instruction forms available only to one CTA. A narrow N dimension alone does not establish any of these conditions.

## Insight: compare useful work on the same hardware

Our GB200 microbenchmarks measured these steady-state rates for dense BF16 MMA with FP32 accumulation:

| CTA group | MMA shape (M × N × K) | Cycles per atom |
| --- | --- | ---: |
| One CTA | 128 × 128 × 16 | 64.2 |
| Two CTAs | 256 × 128 × 16 | 64.1 |
| Two CTAs | 256 × 256 × 16 | 128.1 |

Two independent CTAs on two SMs can each execute a 128-by-128 atom concurrently. Together they cover a 256-by-128 output region at essentially the same arithmetic rate as the joint atom. To cover 256-by-256, each independent CTA executes two atoms: approximately 128.4 cycles, compared with 128.1 for the cooperative atom. These are comparisons derived from the measured atom rates, excluding operand preparation and the surrounding pipeline.

**The larger joint atom does not inherently increase arithmetic throughput per SM.** Its benefit comes from operand reuse and how that reuse changes the pipeline's resource requirements. Keeping the arithmetic work equal exposes the costs that can make one CTA preferable.

## Techniques: keep work independent where sharing is weak

### 1. Keep short MMA chains local

A completion event is easier to amortize over a long chain of MMA operations than over one or two operations. Our empty commit-and-wait microbenchmark measured 51 cycles for one CTA and 104 for two CTAs. These numbers describe the tested completion path; they are neither kernel-launch costs nor a universal additive penalty for every MMA.

For a short product that must complete before dependent scalar work proceeds, retain a one-CTA implementation. For a long reduction, issue multiple MMA operations before waiting when the dependencies and buffer lifetimes allow it. The important quantity is the useful work between exposed completion waits.

### 2. Give unrelated sparse tiles independent loops

Sharing works best when neighboring output tiles need the same operands. Sparse attention can violate that assumption: two query blocks may select different KV blocks.

In our tested VSA design, combining query blocks with different selection lists caused the cooperative path to traverse combined selections and perform additional work. Keeping their traversals independent avoided that expansion:

```text
Combined traversal:
    visit the combined KV selections for the paired query blocks
    perform joint matrix work, masking contributions as required

Independent traversal:
    CTA 0 visits only query block 0's selected KV blocks
    CTA 1 visits only query block 1's selected KV blocks
```

The recorded two-CTA implementation achieved only 0.4–0.5 times the one-CTA throughput for 128-token blocks. This finding applies to that pairing and traversal strategy. A different cooperative design could preserve independent work; the lesson is to share operands that the computation actually reuses. The [VSA article][vsa] discusses the tested tile organizations.

### 3. Use one-CTA-only instruction forms when they fit

Blackwell's `tcgen05.mma.ws` uses `cta_group::1`. Its B-operand collector can reuse an operand across compatible MMA operations. In our M=64, N=256, K=16 BF16 microbenchmark, a collector fill/use chain reduced cycles per atom from 80.2 to 64.2, a 20% reduction.

This is a reason to retain a one-CTA path when the computation benefits from that instruction form and reuse pattern. It does not establish an advantage over every two-CTA alternative. Check the required shapes and collector protocol in the [PTX specification][ptx]. Keep separate kernel instantiations for the selected one-CTA and two-CTA layouts and completion protocols.

## Evidence: distinguish throughput from completion cost

The atom measurements above come from our August 27 GB200 `sm_100a` records, at approximately 2.06 GHz. Throughput tests issued 2048 atoms followed by one commit, reporting the minimum of three repetitions with at most 0.2% spread. Separate completion tests measured the empty commit-and-wait path. The records do not preserve the exact compiler version. The VSA ratios are whole-kernel observations from a different experiment, not predictions derived from the atom timings.

## Applicability and trade-offs

N=128 still permits useful two-CTA sharing. For BF16 with a K stage of 64, two independent 128-by-128 tiles stage 64 KiB of operands in total. A joint 256-by-128 tile stages 48 KiB: each peer holds its A half and half the B columns. That is 25% less logical staged payload, even at this N width. It does not guarantee a corresponding reduction in HBM traffic or runtime.

Choose between complete pipelines using [equal-work, same-GPU measurements][measurement]. Short dependency chains and incompatible sparse selections favor independence; substantial shared operand delivery can favor cooperation.

## Things to remember

- Keep short or unrelated work in independent CTAs when joint completion or extra computation outweighs operand reuse.
- Select the CTA group using actual sharing, instruction requirements, and the complete pipeline. N alone is insufficient.

[two-cta]: https://lpc0220.github.io/blog/two-cta-mma/
[vsa]: https://lpc0220.github.io/blog/vsa-blackwell/
[measurement]: https://lpc0220.github.io/blog/fair-gpu-kernel-measurement/
[ptx]: https://docs.nvidia.com/cuda/parallel-thread-execution/

<!-- Authoring sources, relative to this file:
../../microbench/mma/RESULTS.md, dense ::1 / ::2 / .ws rows and latency rows
../../microbench/mma/README.md, cost model and measurement scope
../../microbench/mma/mb_common.cuh, throughput methodology
../../../source/ptx_isa_9.4.txt, tcgen05.mma.ws syntax
../../../knowledge/instructions/mma/tcgen05_mma.md
../../../../docs/ATTENTION_LEARNINGS.md, VSA cooperation and operand reuse
Published VSA implementation record: /blog/vsa-blackwell/, two-CTA comparison
No fresh GPU measurements were performed for this article.
-->
