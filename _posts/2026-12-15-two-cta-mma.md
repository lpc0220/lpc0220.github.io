---
layout: post
title: "Use a Two-CTA MMA Tile to Share Operand Delivery Across SMs"
author: "Pengcheng Li"
date: "2026-12-15"
description: "Use a cooperative Blackwell MMA tile to increase operand reuse without giving each CTA a wider private operand buffer."
series: "Effective GPU Kernel Programming · Item 1"
---

*Effective GPU Kernel Programming · Item 1*

## Problem: independent CTAs repeat operand delivery

A GEMM kernel can have well-pipelined loads and efficient tensor-core instructions yet deliver the same operand tile into several CTAs' shared memories. Each CTA needs its own operands, even when its neighbor has already loaded some of them. L2 reuse can reduce HBM traffic, but it does not eliminate those separate shared-memory fills.

Consider BF16 GEMM with FP32 accumulation. To compute a 256-by-256 output region using independent 128-by-128 CTA tiles, four CTAs evaluate:

```text
C00 += A0 × B0       C01 += A0 × B1
C10 += A1 × B0       C11 += A1 × B1
```

For a reduction stage of 64 elements, each A slice contains 128-by-64 BF16 values and each B slice contains 64-by-128. Each slice occupies 16 KiB. Across the four independent CTAs, A0, A1, B0, and B1 are each staged twice: **128 KiB of logical operand delivery per reduction stage** for this output region.

Making each independent CTA's N tile wider can reduce duplication, but it increases that CTA's B staging footprint. A deeper operand pipeline may then stop fitting in shared memory. The question is how to obtain the reuse of a larger tile without requiring every CTA to hold all its operands privately.

## Insight: share the MMA tile across a CTA pair

Blackwell's `tcgen05.mma.cta_group::2` lets two cooperating CTAs execute one joint MMA using their distributed operand storage and tensor memory. For the dense BF16 case here, choose a joint output tile with M=256 and N=256. Each peer stages 128 rows of A and 128 columns of B; the joint MMA forms all four products above.

The central insight is **to make the computational tile larger than one CTA's private operand tile**. The two peers collectively stage A0, A1, B0, and B1 once, for **64 KiB per reduction stage**, while each peer still holds only 32 KiB of A-plus-B data.

This byte count compares the same 256-by-256 output region. It counts logical operand payload staged from the global-memory hierarchy into shared memory, excluding output traffic, padding, and transaction overhead. It is not a claim that HBM traffic or kernel time will halve.

![Logical operand delivery for four independent CTA tiles versus a cooperative two-CTA tile.](/assets/images/two-cta-mma/two-cta-mma.svg)

*The same output region requires four independent 128-by-128 tiles or one cooperative 256-by-256 tile. The diagram shows logical slices, not physical SMEM swizzles or TMEM addresses.*

The [PTX specification][ptx] defines the supported shapes, operand layouts, and issue granularity. A two-CTA MMA is also distinct from **TMA multicast**. The former computes with peer-owned operand slices; the latter broadcasts a copy's payload to selected CTAs. Selecting `cta_group::2` on a TMA copy changes completion-barrier routing and does not by itself request a payload broadcast. Build the load path around the actual slices each peer needs.

## Techniques: partition storage, then connect the pipeline

### 1. Partition A along M and B along N

For the selected joint tile, each peer owns half the A rows and half the B columns. Our GEMM stores B in a pretransposed, K-contiguous representation, so the A and B staging tiles have matching 128-by-64 shapes.

The logical change is:

```text
Independent CTA:
    stage the A rows and B columns needed by one 128×128 output tile
    issue one-CTA MMA operations

Cooperating pair:
    peer 0 stages A0 and B0
    peer 1 stages A1 and B1
    one designated issuer launches the joint 256×256 MMA
```

Use the instruction's specified operand distribution and matching descriptors; a global matrix partition is not itself an SMEM layout. Likewise, read each peer's accumulator through the appropriate TMEM layout. In this GEMM design, each peer's epilogue handles 128 output rows across the full N tile.

### 2. Make readiness and release cover both peers

A single issuer does not mean the follower is inactive. Both CTAs load data, participate in the allocation protocol, and drain their output portions. Before the leader issues an MMA, its readiness condition must account for the required transfers from both peers.

The following pseudocode shows the dependency structure, omitting descriptor construction, phase tracking, and the allocation prologue:

```cpp
// Producer role, independently in each peer:
wait_until_stage_is_free(stage);
load_this_peers_A_and_B(stage);
// Transfer completions contribute to the leader's readiness condition.

// MMA role, one designated issuing thread in the leader CTA:
wait_until_both_peers_operands_are_ready(stage);
issue_joint_mma_atoms(stage);       // cta_group::2
signal_stage_free_after_mma(stage); // notify both peers after consumption

// After the reduction:
signal_accumulator_ready_after_mma();
// Each peer's epilogue waits, then drains its own output rows.
```

These helper names express the protocol, not a runnable API. The important edges are load completion before MMA reads, MMA completion before operand-buffer reuse, and accumulator completion before epilogue reads. Our implementation uses transaction barriers for loading and leader-issued completion notifications to release both peers. Merely issuing an MMA does not release its operands.

TMEM allocation and teardown also belong to the pair's protocol. Do not return from the follower while the leader still uses its resources. Keep the `cta_group` setting consistent across the kernel's `tcgen05` operations.

### 3. Spend the saved staging space deliberately

The benefit is not simply a larger accumulator. It is the combination of tile size and pipeline depth that becomes possible within each CTA's resource budget.

For one BF16 reduction stage with K=64:

| Design | A storage per CTA | B storage per CTA | Operand storage per CTA for five stages |
| --- | ---: | ---: | ---: |
| Independent M=128, N=128 | 16 KiB | 16 KiB | 160 KiB |
| Independent M=128, N=256 | 16 KiB | 32 KiB | 240 KiB |
| Cooperative M=256, N=256, per peer | 16 KiB | 16 KiB | 160 KiB |

These totals exclude barriers and epilogue buffers. In the recorded GB200 configuration, the independent N=256 form already exceeded the per-CTA shared-memory capacity at five stages. The cooperative form retained the wider output tile while keeping the five-stage operand footprint at 160 KiB per peer. An independent wider tile with fewer stages remains a legitimate alternative to evaluate.

Accumulator storage still grows: each peer now produces 128-by-256 FP32 values, rather than 128-by-128. Budget TMEM, accumulator buffering, and epilogue work together with shared memory.

## Evidence: wide-N gains, narrow-N overhead

Our May 18 GB200 engineering log compared one-CTA and two-CTA BF16 GEMMs on the same GPU using the same fill mode and a raster advancing along N. Both designs used K stages of 64 and five operand stages. The one-CTA design used N=128; the cooperative design used N=256 for wide-N problems and a smaller N tile for the narrow case.

Selected recorded results are:

| GEMM shape (M, N, K) | One CTA (TFLOP/s) | Two CTAs (TFLOP/s) | Two-CTA speedup |
| --- | ---: | ---: | ---: |
| (14080, 5120, 2048) | 1582 | 1944 | 1.23× |
| (30720, 5120, 2048) | 1591 | 1986 | 1.25× |
| (30720, 2048, 4096) | 1543 | 1934 | 1.25× |
| (30720, 128, 2048) | 702 | 689 | 0.98× |

These are historical whole-kernel comparisons, not an isolated measurement of operand sharing. The designs differ in tile geometry and coordination, and the quoted table does not preserve the exact compiler version or complete clock telemetry. Use the results as evidence of the observed trade-off, rather than as a current benchmark guarantee.

The wide-N results improved by roughly 23–25%, while the selected narrow-N case slightly favored one CTA. The analytical twofold reduction in staged payload did not become a twofold speedup. Matrix execution, epilogue work, cache behavior, and cluster coordination all remain in the runtime.

For a new implementation, use the tools described in the [profiling article][profiling] to check the proposed mechanism: attribute time to load, MMA, and epilogue roles; examine operand traffic; and inspect exposed readiness or reuse waits. The historical table alone cannot establish how much of its gain came from each mechanism.

## Applicability and trade-offs

This technique is promising when adjacent output tiles reuse operands, the joint M/N shape is well utilized, and an independent wider tile would consume too much shared memory or force a shallower pipeline. It is particularly useful to consider tile width and stage count together rather than tuning them independently.

Keep a one-CTA path for work that does not amortize cooperation. Narrow N alone is insufficient: a joint 256-by-128 tile still shares B delivery, and its arithmetic rate is comparable to two independent 128-by-128 tiles on the same two SMs. Short MMA chains, incompatible sparse selections, or resource-heavy epilogues can change the balance. Two-CTA execution adds initialization, completion routing, and a joint resource lifetime; a peer delayed in loading or draining its accumulator can hold up the pair. [Item 2][one-cta] develops these cases.

For sparse attention and other irregular kernels, first check whether the paired work items actually reuse operands. Combining unrelated sparse lists can introduce extra work that outweighs the sharing. Even for dense GEMM, tile order and L2 locality matter. Compare complete configurations using the [same-work, same-GPU measurement procedure][measurement].

The wider tile is one design choice, not a promise of higher hardware peak. [CUTLASS's Blackwell GEMM documentation][cutlass] presents one-SM and two-SM schedules as alternatives for supported shapes and resource budgets.

## Things to remember

- **Use a cooperative MMA tile to obtain more reuse per private operand buffer.** For the example here, two peers produce a joint 256-by-256 tile while each stages only a 128-by-64 slice of A and a 64-by-128 slice of B.
- **Compare equal output work and complete pipelines.** Sharing can reduce staged traffic and preserve pipeline depth; cluster coordination, accumulator storage, tails, and cache locality decide whether it improves runtime.

[ptx]: https://docs.nvidia.com/cuda/parallel-thread-execution/
[cutlass]: https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html
[profiling]: https://lpc0220.github.io/blog/profiling-gpu-kernels/
[measurement]: https://lpc0220.github.io/blog/fair-gpu-kernel-measurement/
[one-cta]: https://lpc0220.github.io/blog/one-cta-mma/

<!-- Authoring sources, relative to this file:
../../../knowledge/instructions/mma/tcgen05_mma.md
../../../knowledge/instructions/tma/tma_load.md
../../../knowledge/building_blocks/mma_warp.md, sections 4.2 and 7.3–7.6
../../../source/ptx_isa_9.4.txt, cp.async.bulk.tensor and tcgen05 sections
../../../../docs/GEMM_LEARNINGS.md, Q54 and Q69
../../kernels/gemm/sm100a/dense_gemm_bf16_log.md, section 10
Runnable repository example: ../../kernels/gemm/sm100a/dense_gemm_bf16.cu
MMA wrapper: ../../primitives/3_tcgen05_mma_f16.cuh
Historical source at a0db6bc: both variants used EPI_SUB_COLS=64.
The later section 11 epilogue race is recorded for EPI_SUB_COLS<=32;
do not silently substitute those configurations into the comparison.
-->
