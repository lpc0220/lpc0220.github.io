---
layout: post
title: "Fold the TMEM Base into Immediates Only Where the Base Spills"
author: "Pengcheng Li"
date: "2026-12-24"
description: "A kernel that allocates all 512 TMEM columns can check the base once and use a literal 0. In a GB200 attention kernel that removed a spilled register under one compiler release and cost up to 6 percent under a newer one: decide from the SASS and an A/B, per compiler."
series: "Effective GPU Kernel Programming · Item 21"
---

*Effective GPU Kernel Programming · Item 21*

## The TMEM base is a runtime value

`tcgen05.alloc` writes the address of the allocated TMEM columns to an SMEM slot. Every TMEM address the kernel uses is that base plus an offset: the lane index in bits 31–16 and the column index in bits 15–0. The compiler cannot know the value, so a warp keeps the base, or base-plus-offset values, in registers for the whole kernel. A persistent MMA warp at its register budget is where such long-lived scalars spill ([Item 82](https://lpc0220.github.io/blog/live-state/) covers the general case).

A BF16 attention forward kernel on GB200 showed the cost. It is persistent, with one CTA per SM and two 128-row query tiles per CTA, head dimension 128. TMEM holds the two score tiles S₀ and S₁ at columns 0 and 128 and the two output tiles O₀ and O₁ at columns 256 and 384: all 512 columns. Built with an earlier compiler release, the grouped-query (GQA) instantiation spilled the base to the stack once and reloaded it 12 times per work item, each time right after an mbarrier wait. The MMA warp waited for its barrier, then waited again for a local-memory load before it could form the TMEM operand of its next MMA.

## A full allocation starts at column 0

On GB200 the PTX ISA gives each CTA 512 TMEM columns of 128 lanes. A 512-column allocation is all of them, so it can only start at column 0, lane 0. The ISA does not state which address `tcgen05.alloc` returns, so treat this as an observation that must be checked. Read the slot once in the prologue, trap if it is not 0, and then use a literal 0. The check is one load, one compare and a branch; after it the value is dead. With the base a compile-time 0, S and O addresses are constants: the compiler encodes them as immediate moves, and no register holds them through the loop.

The argument needs both of these:

- **One allocation of all 512 columns.** With fewer columns, other CTAs on the SM, from this kernel or another, can hold columns, and the base depends on what they hold.
- **512 columns per CTA.** The ISA states this for GB200. On a Rubin GPU the ISA allows exclusive allocations of up to 576 columns, so 512 columns are not all of TMEM there. Keep the trap. The kernel's 76 verification runs on a Rubin GPU passed with the check in place.

## The constant pays only by removing a spill

The constant frees one register. What that buys depends on what the compiler did with the runtime base:

- **Where the base spilled,** the stack reloads disappear. With the earlier compiler release, GQA gained 4% to 6% on two shapes.
- **Where it did not,** the freed register only changes how the compiler schedules other code. There, the earlier release lost 10 to 25 TFLOPS on full-mask multi-head (MHA) attention.

With a newer compiler release the picture reversed. The runtime build had at most 4 stack loads per instantiation and the constant build up to 16, and the constant was slower on five of six shapes, by 0.8% to 6.1% (Evidence).

## The code

```cuda
#include <cstdint>

// D[d_tmem] = A*B, plus D when accumulate != 0. A and B are SMEM descriptors.
__device__ __forceinline__ void mma_bf16(uint32_t d_tmem, uint64_t a_desc, uint64_t b_desc,
                                         uint32_t idesc, uint32_t accumulate) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
               "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}"
               :: "r"(d_tmem), "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(accumulate) : "memory");
}

// Prologue. One CTA per SM; warp 0 takes all 512 columns.
__shared__ uint32_t tmem_slot;
if (threadIdx.x / 32 == 0) {
  const uint32_t slot = (uint32_t)__cvta_generic_to_shared(&tmem_slot);
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(slot) : "memory");
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}
__syncthreads();
if (tmem_slot != 0u) __trap();      // checked once, never read again
constexpr uint32_t tmem_base = 0;   // lane 0, column 0

// MMA warp, one work item: S_i = Q_i * K^T for the CTA's two query tiles.
#pragma unroll
for (int i = 0; i < 2; ++i) {
  const uint32_t s_tmem = tmem_base + i * 128;  // columns 0 and 128; O_i sits at 256 + i * 128
  wait_k_full();
  for (int k = 0; k < 8; ++k)                   // head dimension 128 = 8 steps of K = 16
    mma_bf16(s_tmem, q_desc(i, k), k_desc(k), idesc_qk, k != 0);
  commit_s_full(i);
}

// Teardown, warp 0, after the last TMEM access.
asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tmem_base) : "memory");
```

Compiled for GB200 with stub waits, the two S addresses become immediate moves of 0 and 128. With `tmem_base = tmem_slot` instead, the base and base + 128 stay in registers across the loop.

## Evidence

**BF16 attention forward on GB200, newer compiler release.** Head dimension 128, 32 query heads, FP32 accumulation in TMEM. Two builds of the same source: the runtime base in every instantiation, and the trap-checked 0 in every instantiation. Both passed verification against a CPU reference on all four instantiations at 4 × 240 and 2 × 1,000 tokens, with integer inputs from −3 to 3. Timing: CUDA graph, 5 warm-up and 20 timed launches, mean per launch; 8 rounds per shape on one GPU, the two builds back to back in alternating order. Inputs: a fixed pseudo-random pattern in [−1, 1), and all ones. Median TFLOPS of the runtime build, and the constant build's change:

| Sequences | KV heads | Mask | Pseudo-random: runtime | Constant 0 | All ones: runtime | Constant 0 |
| --- | --- | --- | --- | --- | --- | --- |
| 128 × 240 tokens | 4 | full | 915 | +1.1% | 995 | −0.4% |
| 8 × 4,608 tokens | 4 | full | 1,727 | −2.8% | 1,929 | −6.1% |
| 1 × 75,600 tokens | 4 | full | 1,545 | −3.6% | 1,910 | −2.3% |
| 8 × 4,608 tokens | 32 | full | 1,837 | −1.0% | 1,837 | −1.0% |
| 1 × 75,600 tokens | 32 | full | 1,869 | −0.9% | 1,874 | −0.9% |
| 8 × 4,608 tokens | 32 | causal | 1,573 | −1.0% | 1,578 | −0.8% |

In every cell but one, all 8 paired rounds moved the same way; in the first row with all-ones inputs, the constant was faster in 2 of 8.

**Stack traffic in the SASS of those two builds,** static instruction counts per instantiation:

| Instantiation | Stack loads, runtime base | Constant 0 | Stack stores, runtime base | Constant 0 |
| --- | --- | --- | --- | --- |
| GQA, full mask | 4 | 16 | 2 | 9 |
| GQA, causal | 4 | 10 | 2 | 6 |
| MHA, full mask | 3 | 3 | 1 | 1 |
| MHA, causal | 0 | 9 | 0 | 3 |

**Earlier compiler release, an earlier version of the kernel.** The GQA instantiation reloaded the spilled base 12 times per work item. A paired A/B in both orders on 2 GPUs, in a session that ran about 10% below earlier sessions, inputs not recorded: 8 × 4,608 tokens with 4 KV heads went from 1,798 to 1,907 TFLOPS (+6.1%) and 1 × 75,600 tokens from 1,846 to 1,925 (+4.2%). Full-mask MHA lost 10 and 12 TFLOPS, and 21 and 25 in a retest after a change to the MMA warp.

## When to use it

- **A kernel that allocates all 512 TMEM columns in one `tcgen05.alloc`** on GB200, with the trap check kept.
- **Only where the SASS shows the base spilled:** a stack load of the same slot after barrier waits, feeding TMEM operands.
- **A/B each template instantiation, and again after every compiler upgrade.** The same edit went from +6% to −6% on one shape across compiler releases and kernel revisions.

## Things to remember

- **The ISA does not promise base 0:** a 512-column allocation on GB200 can only start at column 0, but check it once and trap.
- **A constant base pays only by removing a spill:** +4% to +6% on GQA when an earlier compiler spilled the base.
- **With a newer compiler, the constant cost 0.8% to 6.1% on five of six shapes:** re-measure it after every compiler upgrade.
