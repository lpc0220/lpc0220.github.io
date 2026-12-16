---
layout: post
title: "Use One-CTA MMA When Cooperation Does Not Repay Its Cost"
author: "Pengcheng Li"
date: "2026-12-15"
description: "Keep short MMA chains and incompatible sparse work independent, and choose the CTA group around useful operand reuse."
series: "Effective GPU Kernel Programming · Item 2"
---

*Effective GPU Kernel Programming · Item 2*

## Sharing operands couples the peers

[Item 1][two-cta] shares operand delivery across two SMs with two-CTA MMA. That sharing couples the CTAs: each joint MMA needs both peers' operands, and buffer reuse waits for joint completion. One CTA is preferable when independence saves more than sharing gains. A narrow N dimension alone does not establish that.

## The joint atom adds no arithmetic throughput per SM

| CTA group | Atom M × N × K | SMs | Cycles per atom |
| --- | --- | ---: | ---: |
| One CTA | 128 × 128 × 16 | 1 | 64.2 |
| Two CTAs | 256 × 128 × 16 | 2 | 64.1 |
| Two CTAs | 256 × 256 × 16 | 2 | 128.1 |

*BF16 inputs, FP32 accumulation, GB200 (`sm_100a`) at about 2.06 GHz. Steady-state rate of 2048 back-to-back atoms and one commit, minimum of 3 repetitions (≤0.2% spread); operand preparation excluded; compiler version not recorded.*

Two independent CTAs cover 256×128 at the joint atom's rate. Covering 256×256 takes each of them two atoms: 128.4 cycles versus 128.1. **Cooperation pays through operand reuse and its effect on the pipeline, not through a faster datapath.** Three cases favor independence.

### Short MMA chains

A completion wait is amortized over the MMAs issued before it. An empty commit-and-wait took 51 cycles with one CTA and 104 with two; these are latencies of the tested completion path, not costs added to every MMA. When a short product must complete before dependent work, keep it in one CTA. For long reductions, issue many MMAs per wait. What matters is the useful work between exposed waits.

### Sparse tiles with different selections

Sharing helps only when paired tiles need the same operands. In sparse attention, two query blocks may select different KV blocks:

```text
Combined traversal:
    visit the combined KV selections for the paired query blocks
    perform joint matrix work, masking contributions as required

Independent traversal:
    CTA 0 visits only query block 0's selected KV blocks
    CTA 1 visits only query block 1's selected KV blocks
```

Our tested two-CTA VSA design used the combined traversal and did extra work: with 128-token blocks, it reached 0.4–0.5× the one-CTA throughput. This whole-kernel result applies to that pairing and traversal; the [VSA article][vsa] describes the tile organizations.

### One-CTA-only instruction forms

`tcgen05.mma.ws` exists only with `cta_group::1`. Its B collector can reuse B across consecutive MMAs: for M64 N256 K16 BF16, a fill/use chain took 64.2 cycles per atom versus 80.2 without reuse, 20% less. This justifies a one-CTA path when the computation uses that form and reuse pattern; it is not an advantage over every two-CTA alternative. The [PTX specification][ptx] defines the shapes and collector rules.

## N=128 can still favor two CTAs

With BF16 and a K stage of 64, two independent 128×128 tiles stage 64 KiB of operands. A joint 256×128 tile stages 48 KiB: each peer holds its A half and half of B. That is 25% less staged payload at N=128, though not necessarily 25% less HBM traffic or runtime. Choose between complete pipelines with [equal-work, same-GPU measurements][measurement].

## Things to remember

- **Keep short or unrelated work in independent CTAs** when joint completion or extra work outweighs operand reuse.
- **Choose the CTA group from actual sharing, instruction needs, and the complete pipeline.** N alone is insufficient.

[two-cta]: https://lpc0220.github.io/blog/two-cta-mma/
[vsa]: https://lpc0220.github.io/blog/vsa-blackwell/
[measurement]: https://lpc0220.github.io/blog/fair-gpu-kernel-measurement/
[ptx]: https://docs.nvidia.com/cuda/parallel-thread-execution/
