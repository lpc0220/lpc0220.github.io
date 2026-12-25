---
layout: post
title: "Reuse a Shared B Tile Through the MMA Collector on Rubin, Then Measure the Whole Kernel"
author: "Pengcheng Li"
date: "2026-12-24"
description: "How the .collector::b qualifiers of PTX ISA 9.4 let consecutive tcgen05.mma instructions on a Rubin GPU skip re-reading a shared B tile from SMEM, what the reuse does not promise, and what it changed for one MMA and for a complete FP4 GEMM."
series: "Effective GPU Kernel Programming · Item 138"
---

*Effective GPU Kernel Programming · Item 138*

## Consecutive MMAs that share B

A CTA pair that computes two 256-row output tiles against one 256-column B tile issues two `tcgen05.mma` instructions per K step. They name the same B descriptor in SMEM, different A descriptors, and different accumulators in TMEM. Each reads its operands from SMEM. The PTX ISA describes a "TensorCore collector buffer (i.e., special cache)": an MMA may serve an operand from it instead of reading SMEM again, but only when the instruction gives permission.

Before PTX ISA 9.4, the plain `tcgen05.mma` could give that permission for A only (`.collector::a::*`). Reusing B needed the weight-stationary `.ws` form, with four B buffers ([Item 2](https://lpc0220.github.io/blog/one-cta-mma/)). That form exists only as a one-CTA MMA with M of 32, 64 or 128, and without block-scaled kinds, so a two-CTA FP4 GEMM with block scales could not reuse B. PTX ISA 9.4 adds `.collector::b::*` to the plain form, including the two-CTA and block-scaled kinds, with one B buffer. The ISA lists it for the Rubin family (`sm_107f`) only; GB200 and GB300 do not have it.

## A permission, not a buffer

| Qualifier | Meaning (PTX ISA) |
| --- | --- |
| `.collector::b::fill` | Read B from SMEM and keep it in the collector. |
| `.collector::b::use` | B may come from the collector; a previous fill must still be valid. |
| `.collector::b::lastuse` | The same, and the collector may drop B afterwards. |
| `.collector::b::discard` | The default when no B qualifier is given: the collector may drop B. |

Three rules follow:

- **Reuse is opportunistic.** The tensor core may read B from SMEM again even with permission. So B must stay unchanged in SMEM until every MMA that names it has completed. Free the B stage with a commit issued after the last MMA of the group, as for any MMA operand.
- **It saves operand reads, not storage or loads.** The collector is not addressable and its size is not documented. B still takes its SMEM stage, and the TMA still loads it once per K block.
- **Do not rely on what it holds.** In a correctness test on a Rubin GPU with constant inputs, the fill and lastuse pair gave the same D as two plain MMAs, bit for bit. When B was overwritten in SMEM after the fill MMA had completed and before the lastuse MMA was issued, the lastuse MMA read the new B from SMEM.

## Keep the MMAs that share B adjacent

The plain form has one B buffer, and any MMA without a B qualifier defaults to discard. Issue the MMAs that share a B tile back to back: `fill` on the first, `use` on any middle ones, `lastuse` on the last. A schedule that separates them loses the reuse. A later version of the FP4 GEMM below ran one accumulator a few K blocks ahead of the other at the start and end of each work item; those MMAs then ran alone and had to be issued without the collector. The staggered schedule was slower.

## The code

```cuda
// Rubin GPU (sm_107a). One thread of the MMA warp of a CTA pair: two 256 x 256 FP4 tiles share one B tile.
__device__ __forceinline__ void mma_fp4_shared_b(uint32_t d0, uint32_t d1, uint64_t a0, uint64_t a1,
                                                 uint64_t b, uint32_t idesc, uint32_t sfa0, uint32_t sfa1,
                                                 uint32_t sfb, uint32_t accumulate) {
  asm volatile("{\n\t"
               ".reg .pred p;\n\t"
               "setp.ne.b32 p, %9, 0;\n\t"
               "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block32.collector::b::fill"
               " [%0], %2, %4, %5, [%6], [%8], p;\n\t"
               "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block32.collector::b::lastuse"
               " [%1], %3, %4, %5, [%7], [%8], p;\n\t"
               "}" :: "r"(d0), "r"(d1), "l"(a0), "l"(a1), "l"(b), "r"(idesc),
               "r"(sfa0), "r"(sfa1), "r"(sfb), "r"(accumulate) : "memory");
}

for (int kb = 0; kb < k_blocks; ++kb) {
  const int s = kb % STAGES;
  wait_stage_full(s);                              // A0, A1, B and their scales are in SMEM
  for (int k = 0; k < 2; ++k) {                    // two K = 128 steps; descriptors advance 64 bytes
    copy_scales_to_tmem(s, k);
    mma_fp4_shared_b(d_bank0, d_bank1, a0_desc[s] + 4 * k, a1_desc[s] + 4 * k, b_desc[s] + 4 * k,
                     idesc, sfa0[s][k], sfa1[s][k], sfb[s][k], kb != 0 || k != 0);
  }
  commit_stage_empty(s);                           // arrives after both MMAs complete: only then may B change
}
```

## Evidence

**One MMA, operands already in SMEM.** Rubin GPU, two-CTA FP4 MMA of 256 × 256 × 128 (E2M1 with block-32 UE8M0 scales, scales in TMEM), constant inputs, timed in samples of 4,096 MMA pairs that share one operand:

| Pair of MMAs | Cycles per MMA | Throughput |
| --- | --- | --- |
| Plain: both read A and B from SMEM | 134.7 | — |
| Same A, two B tiles, A collector | 133.0 | +1.3% |
| Same B, two A tiles, B collector | 128.0 | +5.2% |

The plain and B-collector rows come from two runs each in ABBA order, with identical cycle counts within each variant. The A-collector row comes from a separate run that measured the plain pair at the same 134.7 cycles. With K of 64 instead of 128, the A collector changed nothing (128.0 cycles). With N from 192 to 256, the B collector gave 3.9% to 9.5% more throughput than the A collector.

**A complete FP4 GEMM, collector on and off.** Rubin GPU, BF16 output. Each CTA pair computes two 256 × 256 tiles that share B, and CTA pairs in four-CTA clusters share A by multicast ([Item 46](https://lpc0220.github.io/blog/multicast-shared-operands/)). The two kernels differed only in the B qualifiers of their 8 MMA instructions, and their outputs were bitwise identical. Constant FP4 inputs (all 1.0) with varying power-of-two scales; 4 alternating rounds per size, each a timed batch of at least 1.7 s; median TFLOPS:

| M × N × K | Without collector | With collector | Change |
| --- | --- | --- | --- |
| 27,136 × 3,072 × 131,072 | 26,902.1 | 27,495.6 | +2.2% |
| 27,136 × 4,096 × 131,072 | 27,244.9 | 27,808.1 | +2.1% |
| 54,272 × 2,048 × 131,072 | 26,670.8 | 27,076.3 | +1.5% |
| 27,136 × 4,096 × 65,536 | 26,399.7 | 27,016.1 | +2.3% |
| 217,088 × 4,096 × 131,072 | 27,359.4 | 27,673.5 | +1.1% |
| 108,544 × 8,192 × 65,536 | 26,002.5 | 25,314.3 | −2.6% |
| 54,272 × 16,384 × 131,072 | 24,438.1 | 23,403.5 | −4.2% |
| 108,544 × 16,384 × 131,072 | 24,510.6 | 22,609.5 | −7.8% |
| 108,544 × 8,192 × 131,072 | 26,643.5 | 24,443.3 | −8.3% |
| Geometric mean | 26,221 | 25,802 | −1.6% |

All 4 rounds of each size moved the same way. A second sweep, in separate processes with separately allocated inputs, gave −1.2%. With random inputs the collector lost on all 9 sizes, −7.3% in geometric mean. The cause of the losses, at N of 8,192 and above and with random inputs, was not measured.

**A later version of the same GEMM,** which splits the work between the GPU's locality domains ([Item 149](https://lpc0220.github.io/blog/locality-domains/)): M 54,272 × N 4,096 × K 32,768, constant inputs, short runs (count not recorded). With the collector: 28,017 to 28,043 TFLOPS. With plain MMAs everywhere: 26,755 to 26,775. The collector was worth +4.7% here.

**Pairing came with the collector.** The paired-tile kernel replaced a one-tile kernel in one step: on M 27,136 × N 7,168 × K 16,384 it went from 16,687.5 to 23,086.1 TFLOPS, and on M 30,720 × N 4,096 × K 8,192 from 17,694.9 to 20,575.4 (constant inputs, two interleaved repeats). Pairing also loads B once for two tiles ([Item 70](https://lpc0220.github.io/blog/tile-bytes-budget/)), so these numbers do not isolate the collector.

**Which operand to keep.** A variant that pairs two 256-column tiles per CTA pair, keeps A in the collector and multicasts B instead of A ran −1.5% at K 65,536 and +2.7% at K 131,072 against the B-collector kernel (M 27,136, N 4,096, constant inputs, two interleaved runs). It also changed the tile shape and the multicast operand, so it does not rank the two collectors.

## When to use it

- **On a Rubin GPU, when consecutive MMAs read the same B tile:** two or more M tiles against one B tile per K step, with an accumulator for each in TMEM.
- **Issue them back to back,** `fill` first and `lastuse` last, and release the B stage only with a commit after the last one.
- **Decide with an A/B that changes only the qualifiers,** on the sizes that matter and with both constant and random inputs: with constant inputs the same GEMM gained up to 2.3% on some sizes and lost up to 8.3% on others, and with random inputs it lost on all of them.
- **Not on GB200 or GB300:** there, B reuse exists only in the one-CTA `.ws` form, without block-scaled kinds.

## Things to remember

- **The B collector is a permission, not storage:** B stays in SMEM, unchanged, until the commit after the last MMA that names it.
- **Alone, it made the two-CTA 256 × 256 × 128 FP4 MMA 5.2% faster,** measured with MMAs issued back to back on the same B.
- **In complete GEMMs with constant inputs it ranged from −8.3% to +4.7%,** and with random inputs it lost on every size: measure it per kernel and per size before keeping it.
